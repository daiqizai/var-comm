# R35-REV — Independent blind adversarial review

## 1. Executive verdict

**Admission decision: 0 / 7 advance to Phase 4.**

Several candidates contain valid and interesting mathematical counterexamples. None currently demonstrates a sufficiently novel communication mechanism that survives the strongest inexpensive competing solution and has a credible, independently testable real-data interpretation.

Blind-1 comes closest. Blind-2 contains the strongest assignment argument. Blind-3 has an especially clean mathematical guarantee, but its principal mechanism is already established prior work.

### Verdict table

Scores are ordered **mathematics / novelty / baseline resistance / feasibility**.

| Candidate | Math | Scores | Total | Verdict | Decisive finding |
|---|---|---|---:|---|---|
| Blind-1 | PASS | 9 / 5 / 5 / 7 | **26** | `DEFER_NEEDS_REDESIGN` | The 16.59-point minimax separation is genuine, but it establishes no population separation on residential electricity traces. |
| Blind-2 | PASS* | 9 / 6 / 2 / 3 | **20** | `DEFER_NEEDS_REDESIGN` | The assignment obstruction is valid and tight, yet a single membership test implements the exact optimum. |
| Blind-3 | PASS | 10 / 2 / 1 / 6 | **19** | `KILL` | The proposed correction matrix is Forster’s gyroscope bias Jacobian expressed in different coordinates. |
| Blind-4 | PASS* | 9 / 4 / 2 / 4 | **19** | `DEFER_NEEDS_REDESIGN` | All reported arithmetic checks out, but a passive one-slot buffer reverses the jitter ordering and removes the additive obstruction. |
| Blind-5 | PASS* | 9 / 2 / 1 / 3 | **15** | `KILL` | Prior work explicitly identifies completion-time selection bias and already prescribes the launch-order correction. |
| Blind-6 | FLAWED | 8 / 2 / 1 / 2 | **13** | `KILL` | The distortion reversal is correct, but the unrestricted coordinate-wise impossibility claim fails and one posterior sample reveals handedness perfectly. |
| Blind-7 | FLAWED | 7 / 4 / 3 / 2 | **16** | `DEFER_NEEDS_REDESIGN` | The enumeration works with independent banks, but the stated marginal channel contract permits a coupling that destroys uniqueness and the five-data separation. |

\* PASS covers the intended generative interpretation. Necessary independence, observability, and timing assumptions are identified below. Some are absent from the written contracts.

### Verification and data custody

I independently recomputed the combinatorial identities, enumerated all 1,296 encoder–decoder actions, evaluated the sequential listening policies, enumerated all 42 three-transmission masks and 63 masks with at most five transmissions, and checked the remaining analytical witnesses.

The computations used in-memory synthetic inputs and exact integers or rational arithmetic where applicable.

| Custody item | Result |
|---|---|
| Repository files created or modified | 0 |
| Dataset files downloaded | 0 |
| Dataset payload bytes read | 0 |
| Individual catalog or development records inspected | 0 |
| Test or holdout records inspected | 0 |
| GPU usage | 0 |
| External verification | Public literature and dataset landing-page metadata only |

Dataset metadata URLs are linked in the corresponding sections. No data-file or individual-record requests were made. The web interface does not expose HTTP transfer-byte counts for literature and metadata pages.

I did not independently issue download requests to confirm the claimed HTTP status codes or exact archive byte counts. Metadata sizes are identified as such.

---

# 2. Per-candidate deep forensic critique

## Blind-1 — Exact contiguous-range compression and single-hole generalization

**Score 26/40 — `DEFER_NEEDS_REDESIGN`**

### 2.1 Independent combinatorial verification

Assume distinct values, or a globally fixed deterministic tie-breaking rule producing a total order.

The maximum of the entire interval identifies the Cartesian-tree root. Recursively querying each remaining left and right interval reconstructs the entire ordered binary tree. Conversely, the Cartesian tree determines every contiguous range maximum through lowest common ancestors.

Every ordered binary tree occurs for some permutation.

Consequently,

\[
C_n=\frac{1}{n+1}\binom{2n}{n}.
\]

My exact calculation gives

\[
C_{72}
=20276890389709399862928998568254641025700.
\]

| Quantity | Independently computed |
|---|---:|
| \(\log_2 C_{72}\) | 133.8969602169 |
| Required Cartesian-tree bits | 134 |
| \(2^{134}\) | 21778071482940061661655974875633165533184 |
| \(2^{134}/C_{72}\) | 1.0740340883 |
| \(\log_2 72!\) | 344.7729375005 |
| Required full-ranking bits | 345 |

All claimed bit ceilings pass.

#### Qualification concerning a genuine nonempty hole

If empty holes are permitted, singleton intervals recover every pairwise comparison directly.

If a hole must contain at least one excluded index, singleton unions recover only nonadjacent pairs directly. Adjacent comparisons remain available through \(Q_1\) when both query families are required.

The stronger statement that strictly nonempty-hole \(Q_2\) alone necessarily determines the complete ranking is false. For example, swapping two adjacent globally smallest elements cannot affect any such query result.

Interestingly, **the 345-bit ceiling survives even under this stricter interpretation**. For each adjacent pair, exclude its two immediate external neighbors. Unless the pair comprises the two smallest elements of the remaining set, a distant lower-valued singleton allows recovery of its ordering.

A union bound shows that at least

\[
1-\frac{71}{\binom{70}{2}}
\]

of all permutations are individually recoverable. Their count alone has logarithm at least \(344.7298\) bits.

The distinction between recovering every ranking and having the same rounded bit lower bound matters.

### 2.2 Depth identity — root depth must be zero

Let

\[
P(T)=\sum_{v\in T}\operatorname{depth}(v).
\]

Each strict ancestor–descendant pair is counted once, so the number of comparable unordered pairs equals \(P(T)\) precisely when

\[
\boxed{\operatorname{depth}(\text{root})=0.}
\]

With root depth one, the corresponding comparable-pair count would be \(P(T)-n\).

Let \(P_n\) denote the sum of internal path lengths over all \(C_n\) trees. Root decomposition gives

\[
P_n=\sum_{k=0}^{n-1}
\left[
P_kC_{n-1-k}
+C_kP_{n-1-k}
+(n-1)C_kC_{n-1-k}
\right].
\]

Using \(C(z)=1+zC(z)^2\),

\[
P(z)=2zC(z)P(z)+2z^2C(z)C'(z).
\]

Solving and extracting coefficients gives

\[
P_n=4^n-(3n+1)C_n.
\]

I also checked this recurrence independently for every integer \(0\le n\le72\).

Thus,

\[
\mathbb E_{\text{uniform shape}}P(T)
=\frac{4^{72}}{C_{72}}-217
=882.8109064025.
\]

Since \(\binom{72}{2}=2556\),

\[
\boxed{\overline D=0.654612321438768.}
\]

The identity passes.

### 2.3 Is the 134-bit adversarial lower bound valid?

**Yes.** The proof requires an explicit pair of adversarial extensions within each tree.

For a fixed tree, construct two descending rankings by depth-first preorder traversal, visiting left children first in one ranking and right children first in the other.

Both preserve every ancestor comparison. Every incomparable pair occurs in opposite orders, because its two endpoints belong to different child subtrees of their lowest common ancestor.

For a tree represented by only one codeword, any pair decoder must therefore incur average error at least \(D(T)/2\) under an equal mixture of these two rankings.

There are

\[
B=2^{134}-C_{72}
=1501181093230661798726976307378524507484
\]

surplus codewords.

At most \(B\) shapes can receive multiple codewords. Even granting each such shape perfect pair decoding, the average error under the constructed adversarial distribution is at least

\[
\frac12\left(
\overline D-\frac{B}{C_{72}}
\right).
\]

This proves

\[
\boxed{L_{\rm worst}\ge0.290289116577534.}
\]

The argument also extends to randomized zero-error \(Q_1\) codes by conditioning on their random seed and averaging against the same adversarial distribution.

The header must be fixed or otherwise unavailable for source-dependent information. If the 18 header bits can encode source features, the 134-bit premise fails.

### 2.4 Four-band construction

The number of ordered band assignments is

\[
N=\frac{72!}{(16!)^3 24!}
=10775351084553391142781657783811183473000.
\]

I obtain

\[
\log_2N=132.984858671741.
\]

Hence 133 bits suffice.

The within-band pair count is

\[
3\binom{16}{2}+\binom{24}{2}=636.
\]

Fair random ordering of unresolved pairs gives

\[
L_{\rm bands}=\frac{636}{5112}
=0.124413145539906.
\]

There is an even cleaner deterministic implementation using the remaining payload bit. Choose between two opposite within-band canonical orderings, selecting whichever produces fewer inversions. Their inversion counts sum to 636, so one has at most 318 errors.

The separation is therefore

\[
\boxed{
0.2902891166-0.1244131455
=0.1658759710
}
\]

or **16.5876 percentage points**.

This is a genuine finite minimax separation.

An independent enumeration also found band sizes \(15,17,19,21\) requiring \(133.9600\) bits before rounding and giving a randomized pair error of \(622/5112=12.1674\%\). The submitted partition is consequently not optimal even within this narrow construction family.

### 2.5 Fatal translation problem

The adversarial source distribution samples Cartesian-tree shapes uniformly, then selects specially constructed opposite linear extensions.

Real time series need not remotely resemble that distribution.

Even uniformly random permutations induce a different tree distribution. Their expected internal path length at \(n=72\) is

\[
2(73)H_{72}-288=421.6783,
\]

well below the uniform-Catalan value of \(882.8109\).

More importantly, incomparability establishes uncertainty only when the decoder has no further predictive information about the ordering. Household load profiles contain calendar structure, repeated routines, autocorrelation and appliance-dependent patterns.

The lower bound says nothing about the resulting conditional pair probabilities.

There is an additional coding concern. The surplus code space contains approximately \(2^{130.14}\) words. A distribution-aware exact tree codec can reserve additional descriptions for common shapes or common rankings while maintaining universal zero-error range-query capability.

The theorem permits this.

### 2.6 Prior art and lethal baselines

The principal ingredients are established.

- [Fischer and Heun](https://ae.iti.kit.edu/download/rmq.pdf) establish the Cartesian-tree and succinct range-query framework.
- [Hypersuccinct Trees](https://arxiv.org/abs/2104.13457) already develops source-adaptive tree compression, including different costs under nonuniform tree sources.
- [CT-Miner](https://arxiv.org/abs/2610.05330v1) explicitly exploits Cartesian-tree equivalence as a coarse temporal representation.
- [Wang, Mazumdar and Wornell](https://arxiv.org/abs/1406.7435) study lossy permutation compression, including subsequence sorting and Kendall-distance distortion.
- [Diametral Pairs of Linear Extensions](https://arxiv.org/abs/0809.1828) establishes the surrounding theory of reversing incomparable pairs.

I did not find an exact prior publication of this particular finite-frame separation. That earns some novelty credit.

The minimum credible experimental comparison would include:

1. Exact Cartesian-tree coding with a development-trained conditional pair decoder.
2. Exact tree coding with source-adaptive allocation of surplus descriptions.
3. A direct 134-bit scalar replay using eight scale bits, 54 two-bit values and 18 one-bit values at predetermined positions.
4. Equal-frame DPCM, DCT and PCA reconstruction.
5. Optimized direct Kendall-distortion permutation coding.
6. Time-of-day and day-of-week prediction with identical public timing information.

A direct replay codec cannot strictly outperform a genuinely exact Cartesian-tree decoder on \(Q_1\), whose error is already zero. It can nevertheless dominate the four-band codec across both tasks and approach the tree on contiguous queries.

### 2.7 Real-data assessment

The [MODERATE Zenodo record](https://zenodo.org/records/20525554) confirms the hourly matrix of 1,300 residential profiles, 8,760 observations per profile, CC-BY-4.0 licensing and an approximately 89.2 MB real-data CSV.

This is the portfolio’s best metadata-supported experimental population.

The independent unit should be the household meter. Overlapping 72-hour windows cannot be treated as independent observations. Shared dates and weather also require sensitivity analysis.

**Verdict:** Preserve the theorem. Redesign the population claim around a measured rate–distortion tradeoff and a strong source-adaptive exact-query comparator.

---

## Blind-2 — Arrival-time-dependent coding and the 1,296-action obstruction

**Score 20/40 — `DEFER_NEEDS_REDESIGN`**

### 2.8 Timing and source model

For every \(h\in\{1,2,3,4\}\),

\[
\mathbb E[D\mid H=h]
=\frac{h+9-h}{2}=4.5.
\]

Also,

\[
P(D\le4\mid H=h)=\frac12,
\qquad
P(D\le8\mid H=h)=1.
\]

The receiver recovers \(H=\min(D,9-D)\).

The feedback timing is causal under zero processing delay, including the \(H=4\) case where feedback arrives exactly at transmission time. Any strictly positive processing requirement would invalidate that last case unless the transmission schedule changes.

The numerical claims require the request to be conditionally independent of the source bits and the delay branch given \(X,H\). The displayed marginal \(P(J\mid X,H)\) alone does not imply this.

For example, request the minority coordinate exactly when \(U=V=0\). The stated request probabilities still hold, but transmitting the majority coordinate now permits perfect recovery because a minority request reveals that its answer is zero.

I use the intended independent request kernel below.

### 2.9 Exact enumeration of all 1,296 actions

There are

\[
2^{2^2}=16
\]

binary encoders and

\[
3^{2\cdot2}=81
\]

decoders assigning \(0,1,\bot\) to each message–request pair.

For \(p=P(J=U)=3/4\), the Bayes-decoded encoder classes are:

| Encoder family | Number | Minimum loss |
|---|---:|---:|
| \(U,\neg U\) | 2 | \(1/4\) |
| \(V,\neg V\) | 2 | \(3/4\) |
| Singleton-versus-three partitions | 8 | \(3/4\) |
| Constants and parity/complement | 4 | \(1\) |

The roles reverse for \(p=1/4\).

For a singleton partition, the singleton reveals both bits exactly. The three-element cell gives at best a \(1/3\) error probability for either bit, so predicting costs \(4/3>1\). Abstention is optimal there.

The full decoder enumeration gives the following smallest losses in each context.

| Loss | Number of deterministic actions |
|---:|---:|
| \(4/16\) | 2 |
| \(6/16\) | 8 |
| \(8/16\) | 8 |
| \(10/16\) | 4 |
| \(12/16\) | 26 |

The optimum is attained by exactly two actions for each requested-coordinate majority.

Averaging over either missing context produces \(p=1/2\). Sending either bit and abstaining on the other gives the optimal loss \(1/2\).

Therefore,

\[
\boxed{L_{\rm joint}=\frac14,\qquad
L_{\rm source}=L_{\rm channel}=\frac12.}
\]

### 2.10 Assignment-cycle proof

Consider additive scores

\[
s_a(X)+h_a(j)
\]

with a context-independent tie-breaking rule. Let the four universally relevant optimal actions be

\[
\mathcal A=\{A_0,A_1,B_0,B_1\},
\]

where \(A\) denotes the two representations of \(U\) and \(B\) those of \(V\).

Choose a maximum-weight bijection

\[
\sigma\in\arg\max_{\sigma}
\sum_{j=1}^{4}h_{\sigma(j)}(j).
\]

Construct the row

\[
X_\sigma=\{j:\sigma(j)\in B\}.
\]

Because \(\sigma\) is bijective, this set contains exactly two columns and is an admissible source context.

In this row, each assigned action belongs to the incorrect family.

Suppose an additive selector is optimal in all four columns. Let \(w_j\) be its winning action in column \(j\). Then \(w_j\) belongs to the family opposite \(\sigma(j)\).

Create a directed graph with edges

\[
\sigma(j)\longrightarrow w_j.
\]

**Every vertex has exactly one outgoing edge.** This follows from bijectivity of \(\sigma\). The winners need not be distinct.

A finite functional graph necessarily contains a directed cycle. Suppose its vertices are \(a_1,\ldots,a_k\), with corresponding columns \(j_1,\ldots,j_k\).

The winning inequalities imply

\[
s_{a_{i+1}}(X_\sigma)+h_{a_{i+1}}(j_i)
>
s_{a_i}(X_\sigma)+h_{a_i}(j_i).
\]

A fixed tie priority can be implemented through infinitesimal action-specific offsets. Alternatively, at least one inequality must be strict around a priority-consistent cycle.

Summing cancels the source scores:

\[
\sum_i h_{a_{i+1}}(j_i)>
\sum_i h_{a_i}(j_i).
\]

Rotating assignments along that cycle creates a strictly better bijection, contradicting maximality.

**The proposed cycle argument is correct.** Repeated winners cause no problem.

Allowing arbitrary context-dependent tie-breaking destroys the result because identically zero scores could then implement an arbitrary lookup function.

### 2.11 The lower bounds are also tight

At least one of the 24 equally probable cells must be suboptimal.

The full-action regret per such cell is at least

\[
\frac38-\frac14=\frac18.
\]

The Bayes-encoder regret is at least

\[
\frac34-\frac14=\frac12.
\]

Consequently,

\[
L_{\rm add,1296}\ge\frac14+\frac1{192},
\]

\[
L_{\rm add,16}\ge\frac14+\frac1{48}.
\]

I independently constructed additive scores attaining both bounds.

Use action ordering \(A_0,A_1,B_0,B_1\). Let the four channel-score rows be

\[
H=
\begin{pmatrix}
30&45&20&35\\
10&0&10&5\\
45&45&0&45\\
15&15&20&10
\end{pmatrix}.
\]

For source subsets \(12,13,14,23,24,34\), use

\[
S=
\begin{pmatrix}
1&0&0&2\\
16&0&17&0\\
0&6&0&7\\
12&0&8&11\\
7&0&0&11\\
0&7&1&0
\end{pmatrix}.
\]

Direct score evaluation gives exactly one incorrect family choice, in cell \((34,1)\). This attains the 16-encoder bound.

For the full-action class, add one action with loss \(3/8\) in that cell. Give it source score 100 only in row 34 and channel score 100 only in column 1, using sufficiently negative scores elsewhere. It replaces exactly that incorrect winner.

Thus,

\[
\boxed{L_{\rm add,1296}=0.2552083333,}
\]

\[
\boxed{L_{\rm add,16}=0.2708333333.}
\]

The claimed lower bounds are exact optima.

### 2.12 Four-valued extension

The context count checks out:

\[
\binom{48}{24}=32,247,603,683,100.
\]

The extension needs four equiprobable values per coordinate, a four-symbol forward message and the same loss structure.

For completeness, consider a message cell of size \(s\) among the 16 equiprobable source pairs. Measure loss in quarter-units before averaging over source pairs.

- Predicting the majority-requested coordinate alone costs at least \(s+12(s-4)_+\).
- Predicting only the minority coordinate costs at least \(3s\).
- Predicting both costs at least \(4(s-1)\) for nonempty cells.
- Abstaining on both costs \(4s\).

Every cell therefore costs at least \(2s-4\), with equality only for a complete four-element majority-coordinate row.

Summing over four messages gives the optimum \(16/64=1/4\). Each coordinate family has \(4!=24\) optimal representations.

The same 48-vertex assignment argument applies.

However, even a guaranteed conditional regret of \(1/8\) in one cell gives only

\[
\frac{1}{8\cdot48\binom{48}{24}}
\approx8.08\times10^{-17}.
\]

The combinatorial extension provides virtually no quantitative experimental separation through this argument. It also requires 45 feedback bits for the source subset and a redesigned delay law.

### 2.13 Lethal baseline and prior art

The optimal joint policy is simply

\[
M=
\begin{cases}
U,&H\in X,\\
V,&H\notin X.
\end{cases}
\]

Its implementation requires one membership test. Equivalently,

\[
\mathbf 1[H\in X]=x^\top e_H.
\]

A 24-entry lookup table achieves identical performance.

More seriously, the conditional demand is explicitly programmed into \(P(J\mid X,H)\). Once \(H\) is observed, the actual branch of \(D\) has no additional role in the intended request model.

The construction isolates an interaction between two observed variables. Its interpretation as arrival-time semantics remains unsupported.

Relevant prior work includes [Biased Random Access Codes](https://arxiv.org/abs/2302.08494), [goal-oriented remote inference under two-way delay with memory](https://arxiv.org/abs/2311.11143), and [probabilistic viewport-aware video rate adaptation](https://arxiv.org/abs/1906.08575).

The exact assignment construction deserves some independent theoretical interest.

### 2.14 Real data

[Corbillon et al.](https://3dvar.com/Corbillon2017360.pdf) report 59 users watching five 70-second videos.

Head trajectories can support causal viewport prediction without downloading the video streams themselves. They do not establish a measured forward/reverse channel, the prescribed paired-delay distribution, or the required matching of conditional means.

The transfer requires independently observed network trajectories and a task-demand process derived from future head orientation.

**Verdict:** Retain the assignment lemma as a mathematical result. Require a different empirical mechanism before pilot admission.

---

## Blind-3 — Noncommutative gyroscope bias correction

**Score 19/40 — `KILL`**

### 2.15 Sign and multiplication side

Take

\[
\dot R_b=R_b[\omega-b]_\times,\qquad
\dot R_0=R_0[\omega]_\times,
\]

with both initial rotations equal to \(I\).

Define the left correction

\[
E=R_bR_0^\top.
\]

Differentiation gives

\[
\begin{aligned}
\dot E
&=R_b[\omega-b]_\times R_0^\top
-R_b[\omega]_\times R_0^\top\\
&=-R_b[b]_\times R_0^\top\\
&=-E[R_0b]_\times.
\end{aligned}
\]

The sign is negative. The proposed correction belongs on the left:

\[
\boxed{
\widetilde R_b(T)=
\exp\left(-\left[\int_0^T R_0(t)b\,dt\right]_\times\right)R_0(T).
}
\]

This part is correct.

### 2.16 Exact witness

Each trajectory consists of two unit-duration constant-rate segments. Let

\[
a=\frac{\pi}{2},\qquad b_0=0.05,\qquad
s=\sqrt{a^2+b_0^2}.
\]

The two biased quaternion products have identical scalar and \(y\)-components, with opposite \(z\)-components of magnitude

\[
z=\frac{2ab_0}{s^2}\sin^2(s/2).
\]

Their angular separation is

\[
d=4\arcsin|z|.
\]

Numerically,

\[
z=0.0318240679763,
\]

\[
\boxed{d=7.29477080385^\circ.}
\]

Both nominal endpoints equal \(I\). Both rate histograms contain one second at each of the two rates, and both nominal integrated squared rates equal \(2a^2\).

Every decoder using only those common summaries must incur at least \(d/2=3.6473854^\circ\) error on one trajectory.

### 2.17 Uniform noncommutativity bound

Write

\[
u(t)=-R_0(t)b,\qquad
v(t)=\int_0^t u(s)\,ds,
\]

with \(\|u(t)\|\le\beta\), and define

\[
F(t)=\exp([v(t)]_\times).
\]

The body angular velocity of \(F\) is

\[
\operatorname{vee}(F^\top\dot F)
=\int_0^1\exp(-s[v]_\times)u(t)\,ds.
\]

Using the rotation displacement bound,

\[
\begin{aligned}
\left\|\operatorname{vee}(F^\top\dot F)-u(t)\right\|
&\le\int_0^1s\|v(t)\|\|u(t)\|\,ds\\
&\le\frac12\beta^2t.
\end{aligned}
\]

Bi-invariance of angular distance gives

\[
d(E(T),F(T))
\le\int_0^T\frac12\beta^2t\,dt
=\boxed{\frac{(\beta T)^2}{4}}.
\]

This is a valid nonasymptotic bound. It avoids relying on an unjustified truncation of the Magnus expansion.

### 2.18 Quantization and frame accounting

Assume four quaternion components independently quantized on \([-1,1]\) using 11 bits each, followed by normalization.

The Euclidean quaternion perturbation is at most \(2/2047\). Its angular contribution is bounded by

\[
2\arcsin(2/2047).
\]

Each of the nine matrix entries uses seven bits. Since \(A\) is an average of rotations, its entries lie in \([-1,1]\).

Thus,

\[
\|\widehat A-A\|_2\le\|\widehat A-A\|_F
\le\frac3{127}.
\]

The resulting perturbation of the correction rotation is at most \(3T\beta/127\).

For \(T=2,\beta=0.05\):

| Error source | Bound in radians | Bound in degrees |
|---|---:|---:|
| Quaternion quantization | 0.00195407945 | 0.111961° |
| Matrix quantization | 0.00236220472 | 0.135344° |
| Noncommutativity | 0.00250000000 | 0.143239° |
| **Total** | **0.00681628418** | **0.390544°** |

The budget also closes:

\[
18+44+63+3=128.
\]

The claimed \(<0.40^\circ\) bound passes.

It assumes exact integration of the adopted continuous-time or piecewise-constant signal model. Generic numerical quadrature, sampling error, sensor noise, bias drift and physical ground-truth uncertainty are outside the guarantee.

### 2.19 Prevalence bracket

Let \(R_{\rm naive}\) denote the naive correction and define

\[
e_0=d(R_{\rm naive},R_b),
\qquad
g=d(R_{\rm naive},\widetilde R_b).
\]

Whenever \(d(R_b,\widetilde R_b)\le\delta\), reverse triangle inequality gives

\[
|e_0-g|\le\delta.
\]

Therefore,

\[
\boxed{
P(g>\tau+\delta)
\le P(e_0>\tau)
\le P(g>\tau-\delta).
}
\]

This is exact under these definitions. The proposal does not explicitly define \(g\), so any different proxy requires a separate proof.

### 2.20 Fatal prior-art subsumption

Let

\[
J_R=-R_0(T)^\top\int_0^T R_0(t)\,dt.
\]

By conjugation,

\[
\exp(-T[Ab]_\times)R_0(T)
=R_0(T)\exp([J_Rb]_\times).
\]

Hence

\[
\boxed{J_R=-T R_0(T)^\top A.}
\]

This is exactly the right-perturbation gyroscope bias Jacobian at the nominal trajectory.

[Forster et al., RSS 2015](https://www.roboticsproceedings.org/rss11/p06.html) established manifold preintegration. Their subsequent [T-RO treatment, Equation 44](https://arxiv.org/pdf/1512.02363#page=9), explicitly updates the preintegrated rotation by multiplying it by the exponential of its bias Jacobian times the bias update.

For piecewise-constant rates, the integral expression corresponds to the discrete preintegration derivative when the appropriate within-step Jacobians are included.

The proposed method is therefore algebraically equivalent to the established correction.

[Shalaby et al.](https://arxiv.org/pdf/2310.08686#page=4) further develop communicated preintegrated measurements with bias estimation and uncertainty handling. Their particular transmitted quantity differs from this 128-bit packet.

[PLATO](https://arxiv.org/abs/2609.06450) concerns learned IMU bias dynamics and uncertainty optimization. It is adjacent prior work, not the primary subsumption argument.

The explicit finite-bit certificate and compact two-trajectory witness could be useful technical observations. They do not establish a new communication mechanism.

### 2.21 Real data and decisive baseline

[UCI 341](https://archive.ics.uci.edu/dataset/341/smartphone%2Bbased%2Brecognition%2Bof%2Bhuman%2Bactivities%2Band%2Bpostural%2Btransitions) confirms 30 volunteers, raw 50 Hz triaxial gyro measurements and a listed 75.9 MB download.

Synthetic bias injection is tractable. The dataset does not provide independently measured true gyro bias and ground-truth orientation sufficient to establish physical calibration accuracy.

The decisive baseline is the same 128-bit frame, carrying the corresponding normalized Forster Jacobian with identical quantization. Its predictions can be made exactly identical through a coordinate transformation.

**Verdict:** Kill the proposed mechanism. Preserve the finite-rate bound as a possible supporting result for a genuinely different codec.

---

## Blind-4 — Higher jitter and optimal time-critical inference

**Score 19/40 — `DEFER_NEEDS_REDESIGN`**

### 2.22 Probability and timing assumptions

I assume independent uniform \(X,T,H\), an error-free packet containing the true label, and delay independent of the label conditional on the channel state.

The receiver knows whether the process survives to slot two. It does not know the deadline in advance.

Let

\[
p=P(D=1),\qquad q=P(D=2).
\]

Both channels have mean two. Their variances are

\[
2(0.30)=0.60,\qquad2(0.45)=0.90.
\]

The actual on-time probability is

\[
P(D\le T)=p+\frac q2=\frac12
\]

for both channels.

The local Bayes risks are \(0.30\) and \(0.25\), averaging to \(0.275\).

### 2.23 Complete sequential-policy enumeration

Let \(a=P(Y=1\mid T=1,X)\), \(b=P(Y=1\mid T=2,X)\), startup cost \(c=0.13\), continuation cost \(k=0.01\).

Relative to always predicting zero, the expected gains are

\[
G_{00}=0,
\]

\[
G_{10}=p\frac{a+b}{2}-c,
\]

\[
G_{01}=\frac{qb-c}{2},
\]

\[
G_{11}=p\frac{a+b}{2}
+\frac{qb}{2}
-c-\frac{(1-p)k}{2}.
\]

The final continuation charge applies exactly when the process survives and no first-slot packet was received.

The full recomputed table follows.

| Context | \(4000G_{00}\) | \(4000G_{10}\) | \(4000G_{01}\) | \(4000G_{11}\) | Optimum |
|---|---:|---:|---:|---:|---|
| E,S | **0** | −160 | −164 | −78 | 00 |
| E,J | 0 | 20 | −236 | **33** | 11 |
| L,S | 0 | −220 | −4 | **22** | 11 |
| L,J | **0** | −70 | −196 | −17 | 00 |

All entries pass.

Consequently,

\[
L_S^*=0.275-\frac{22}{8000}=0.27225,
\]

\[
L_J^*=0.275-\frac{33}{8000}=0.270875.
\]

The joint average is

\[
\boxed{L_{\rm joint}=0.2715625.}
\]

With zero continuation cost, the four \(4000G_{11}\) values become

\[
(-64,44,36,-6),
\]

giving

\[
\boxed{L_J^*=0.2695,\qquad L_S^*=0.2705.}
\]

These claims also pass.

### 2.24 Additive obstruction and restricted policies

The optimum alternates between 00 and 11 across the four cells.

Their score difference under additive selection is \(s(X)+h(H)\). It cannot have a strict positive sign on one diagonal and a strict negative sign on the other.

The minimum per-cell regrets from choosing a different action are

\[
(78,13,22,17)/4000.
\]

Every additive selector therefore loses at least \(13/16000\).

The bound is tight. Give 00 score zero, 11 source scores \((-3,2)\) and channel scores \((0,-3)\), and 10 source scores \((-5,-10)\) and channel scores \((0,8)\). Suppress 01.

The resulting choices are

\[
(00,10,11,00).
\]

Only the E,J cell is suboptimal.

Thus,

\[
\boxed{L_{\rm additive}=0.272375.}
\]

Averaging the original gain table before optimizing gives the complete comparison.

| Policy | Loss | Excess over joint |
|---|---:|---:|
| Joint Bellman policy | 0.2715625 | 0 |
| Best four-action additive | 0.2723750 | 0.08125 pp |
| Channel-only | 0.2740000 | 0.24375 pp |
| Source-only | 0.2746875 | 0.31250 pp |
| Always local | 0.2750000 | 0.34375 pp |

The proposed arithmetic survives.

### 2.25 A one-slot buffer reverses the conclusion

Consider a receiver capable of retaining an arriving first-slot packet for later retrieval. It still pays the same startup charge to retrieve the label in slot two if the deadline survives.

Then only the 01 gain needs to change:

\[
G_{01}^{\rm buf}=\frac{(p+q)b-c}{2}.
\]

Its four scaled values become

\[
(-92,-128,188,92).
\]

The resulting optimal scheduling table is

| Context | Optimal schedule | \(4000G^*\) |
|---|---|---:|
| E,S | 00 | 0 |
| E,J | 11 | 33 |
| L,S | 01 | 188 |
| L,J | 01 | 92 |

Now,

\[
L_S^{\rm buf}=0.275-\frac{188}{8000}
=\boxed{0.2515},
\]

\[
L_J^{\rm buf}=0.275-\frac{125}{8000}
=\boxed{0.259375}.
\]

**The lower-jitter channel wins by 0.7875 percentage points.**

The revised optimal policy is also additively representable. Give 01 a sufficiently large source-specific advantage in L, then compare 00 and 11 by channel in E.

This sensitivity is decisive for the proposed mechanism.

### 2.26 What remains valid?

There is a real underlying effect. If listening were completely free, the higher-jitter channel would still have lower average loss:

\[
L_S^{\rm free}=0.1485,\qquad
L_J^{\rm free}=0.14025.
\]

The rationale is straightforward. The probability of receiving useful information by the deadline is weighted by the label uncertainty at that deadline. Equality of unweighted on-time probabilities does not imply equality of those weighted values.

A sleeping radio that physically misses packets is plausible. Duty-cycled protocols such as [X-MAC](https://home.cs.colorado.edu/~rhan/Papers/CU-CS-1008-06.pdf) explicitly address intermittent receiver availability.

What remains unsupported is the specific relative valuation of a wakeup at 13% of a classification mistake, the continuation ratio of 13:1, and the exclusion of lower-energy reception options.

[Timely Communications for Remote Inference](https://arxiv.org/abs/2404.16281), [application-timing-aware scheduling](https://arxiv.org/abs/2306.03750), and [active sequential hypothesis testing](https://arxiv.org/abs/1203.4626) already establish much of the surrounding decision-theoretic framework.

### 2.27 Data feasibility

[UCI Spoken Arabic Digit](https://archive.ics.uci.edu/dataset/195/spoken%2Barabic%2Bdigit) confirms 8,800 utterances, 88 speakers, MFCC sequences and a listed 14 MB download.

There is an important causal problem. A recorded endpoint is available retrospectively. A real receiver cannot necessarily know the exact endpoint when it occurs, and a sender transmitting a perfect digit label before the utterance ends may possess information unavailable to the receiver for reasons unrelated to the communication mechanism.

The relevant independent unit is the speaker. Even treating all 8,800 utterances as independent would be optimistic for reliably resolving the claimed \(0.0008125\) additive gap.

**Verdict:** Require a measured receiver-energy model, causal packet content, and a substantial robustness region before reopening.

---

## Blind-5 — First-to-pass parallel verification bias

**Score 15/40 — `KILL`**

### 2.28 Exact race probability

For each independent candidate,

\[
P(A)=0.90,\quad P(B_f)=0.05,\quad P(B_s)=0.05.
\]

The B family wins in exactly two disjoint situations:

1. At least one fast B candidate exists.
2. Every candidate is slow B.

Therefore,

\[
\boxed{P(B\text{ wins})=1-0.95^K+0.05^K.}
\]

The conditional mean verification times satisfy

\[
E[C\mid A]=2,\qquad E[C\mid B]=\tfrac12(1+3)=2.
\]

A pairwise A-versus-B race gives B a 50% win probability. This is not a literal 50% probability of tied completion times. For two unrestricted independent draws, the probability of equal completion times is

\[
0.9^2+0.05^2+0.05^2=0.815.
\]

Assume an independent target drawn from the same conditional posterior, with the two families disagreeing on the hidden behavioral query.

The silent error is then

\[
e_K=0.9P(B\text{ wins})+0.1P(A\text{ wins})
=0.1+0.8P(B\text{ wins}).
\]

| \(K\) | B wins | Silent error |
|---:|---:|---:|
| 1 | 10.0000% | 18.0000% |
| 2 | 10.0000% | 18.0000% |
| 4 | 18.5500% | 24.8400% |
| 8 | 33.6580% | 36.9264% |
| 16 | 55.9873% | 54.7899% |
| 32 | 80.6289% | 74.5031% |
| 64 | 96.2476% | **86.9981%** |

The error tends to 90%.

The verification predicate is exact for \(f(0)=0\). It is incomplete for functional correctness. An exact verifier of the entire intended behavior would eliminate this example.

### 2.29 Whole-program ranking variant

Under uniform probability within each family,

\[
p_A=\frac{0.9}{1152}=\frac1{1280},
\]

\[
p_B=\frac{0.1}{64}=\frac1{640}.
\]

Every individual B program has twice the posterior probability of every A program.

The 64 highest-probability distinct programs are therefore all B. Selecting exclusively among them incurs 90% behavioral error.

An unconditional posterior sample has 18% error. Exact posterior behavioral consensus selects A and incurs 10%.

These comparisons are valid, with two qualifications:

- Random priority restricted to the top-64 list still returns B and incurs 90% error.
- Finite-sample majority voting approaches 10% error. It does not attain exactly 10% for every finite \(K\).

The restricted-support ranking phenomenon and asynchronous race phenomenon are distinct mechanisms.

### 2.30 The missing \(p_{\rm pass}<1\) analysis

Suppose each independent draw passes with probability \(p\), and the distribution conditional on passing remains the proposed distribution.

The probability of finding any passing candidate is

\[
S_K=1-(1-p)^K.
\]

The probability of a B winner, conditional on at least one pass, becomes

\[
\boxed{
P(B\mid\text{success})=
\frac{
1-(1-0.05p)^K
+(1-0.95p)^K
-(1-p)^K
}{
1-(1-p)^K
}.
}
\]

For \(K=64\):

| Per-candidate pass probability | Any pass | Conditional silent error |
|---:|---:|---:|
| 1.00 | 100% | 86.998% |
| 0.50 | ≈100% | 74.173% |
| 0.10 | 99.882% | 32.021% |
| 0.01 | 47.440% | 18.223% |

The mechanism persists when passing candidates are sufficiently numerous. Its magnitude diminishes substantially in the sparse-pass regime.

A proper operational metric must price timeout, abstention and computational expenditure alongside silent error.

### 2.31 Equal-compute and scheduling collapse

With every candidate passing, the expected completion time of the first result is

\[
E[C_{\min}]=1+0.95^K+0.05^K.
\]

At \(K=64\), this is approximately 1.0375 time units.

Under ideal instantaneous cancellation, the corresponding parallel work is approximately

\[
64(1.0375)=66.4
\]

worker-time units, compared with two for a single sample.

The obvious controls are:

- \(K=1\).
- Fixed launch-order priority among passing candidates.
- Random priority independent of runtime.
- A fixed computation window followed by execution-based selection.
- Behavioral clustering and MBR-Exec.
- Direct transmission of the requested behavioral answer when that answer is observable at the sender.

The race is defeated by the first three controls in the proposed instance. The latter controls can improve beyond posterior sampling.

Latency constraints could make launch-order priority costly, but no meaningful deadline tradeoff is specified.

### 2.32 Prior-art subsumption

This candidate has a particularly damaging prior-art match.

[Alamoudi et al., 2024](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0294015) discuss exactly why accepting the first completed simulations biases the selected population toward fast-running parameters. Their dynamic scheduling correction retains accepted simulations according to their launch order.

[Scott et al., 2015](https://mason.gmu.edu/~escott8/publication/2015-gecco-Scott-SW/) independently identify evaluation-time bias in asynchronous evolutionary computation.

For program generation:

- [AlphaCode](https://arxiv.org/abs/2203.07814) uses execution filtering and behavioral clustering.
- [Shi et al., MBR-Exec](https://aclanthology.org/2022.emnlp-main.231/) introduces execution-based minimum Bayes risk selection. The supplied venue attribution is incorrect. This paper appeared at **EMNLP 2022**.
- [Generative Verification of Evolving Code States](https://arxiv.org/abs/2612.29253v1) addresses intermediate-state verification and costly test evaluation. It is adjacent to the application.

The exact numerical race is memorable. The underlying scheduling bias and corrective policy are already documented.

### 2.33 Real-data feasibility

The [LBPP release paper](https://arxiv.org/abs/2407.07565) confirms a publicly released benchmark of 161 programming prompts.

It does not supply the required posterior over correct and partially correct candidate programs, repeated independent runtime distributions and a communication channel.

Generating thousands of candidates, securely executing them, measuring timing and separating public verification from sealed evaluation would dominate the pilot cost.

**Verdict:** Kill. A code-generation systems study might be justified independently if it introduces an actual constrained-deadline problem and a new estimator.

---

## Blind-6 — Orthogonal projection and handedness

**Score 13/40 — `KILL`**

### 2.34 Expected distortion

The three proper rotations satisfy

\[
D_1+D_2+D_3=-I.
\]

Thus,

\[
M=E[D]=-\frac13I.
\]

For any \(Q\in O(3)\),

\[
\begin{aligned}
R(Q)
&=E\|Q-D\|_F^2\\
&=6-2\operatorname{tr}(Q^\top M)\\
&=\boxed{6+\frac23\operatorname{tr}(Q)}.
\end{aligned}
\]

The unique closest orthogonal matrix to \(M\) is \(-I\), whose determinant equals \(-1\).

Its risk is

\[
R(-I)=4.
\]

For any proper three-dimensional rotation,

\[
\operatorname{tr}(Q)=1+2\cos\theta\ge-1.
\]

Therefore,

\[
\min_{Q\in SO(3)}R(Q)=\frac{16}{3}.
\]

The relative reduction in expected **squared** Frobenius distortion is

\[
1-\frac{4}{16/3}=\frac14.
\]

The claimed 25% reduction is correct. It would be inaccurate to describe this as a 25% reduction in unsquared Frobenius distance.

### 2.35 Finite-\(K\) sampling law

Let \(N_i\) count draws of \(D_i\).

The sample average is diagonal with entries

\[
\frac{2N_i-K}{K}.
\]

For odd \(K\), no diagonal entry vanishes. At most one can be positive.

Define

\[
u_K=P\left(\operatorname{Bin}(K,1/3)>K/2\right)
=\frac1{3^K}
\sum_{j=(K+1)/2}^{K}\binom Kj2^{K-j}.
\]

The projected average equals one of the proper \(D_i\) precisely when one count has an absolute majority. These events are disjoint.

Hence,

\[
\boxed{P(\text{wrong handedness})=1-3u_K.}
\]

The expected risk against an independent target is

\[
\begin{aligned}
R_K
&=(1-3u_K)4+3u_K\frac{16}{3}\\
&=\boxed{4+4u_K}.
\end{aligned}
\]

| Odd \(K\) | \(u_K\) | Handedness error | Expected squared distortion |
|---:|---:|---:|---:|
| 1 | \(1/3\) | 0% | 5.33333 |
| 3 | \(7/27\) | 22.222% | 5.03704 |
| 5 | \(17/81\) | 37.037% | 4.83951 |
| 7 | \(379/2187\) | 48.011% | 4.69319 |
| 9 | \(2851/19683\) | 56.546% | 4.57938 |
| \(\infty\) | 0 | 100% | 4.00000 |

Monotonicity along odd \(K\) also holds. Setting \(K=2m+1\) and \(p=1/3\),

\[
u_{K+2}-u_K
=P(N=m)p(2p-1)<0.
\]

Even sample counts require a separate tie convention for singular empirical means.

### 2.36 Dual context and overclaimed impossibility

The dual puts probability \(1/2\) on \(-I\) and \(1/6\) on each \(-D_i\).

All four matrices have determinant \(-1\).

For any fixed diagonal coordinate, the probability of \(+1\) is

\[
2\cdot\frac16=\frac13,
\]

matching the first context. Every off-diagonal entry vanishes in both.

Thus all elementwise marginal distributions match exactly, as does their mean.

A decoder receiving only those marginal distributions cannot distinguish equiprobable contexts. Its handedness error is at least 50%.

The broader coordinate-wise claim is false.

Consider the coordinate-wise estimator

\[
\widehat Q_{ij}=D^{(1)}_{ij}.
\]

It copies the corresponding entry of the first jointly sampled matrix. Every coordinate is computed individually, yet the assembled matrix inherits the correct determinant with probability one.

The proposed indistinguishability conclusion needs an explicit information restriction eliminating joint sample identity and cross-coordinate dependence.

### 2.37 Prior art and lethal correction

[Moakher, 2002](https://lcvmwww.epfl.ch/publications/data/articles/63/Means_and_Averaging_in_the_Group_of_Rotations.pdf#page=7) derives the projected arithmetic mean on \(SO(3)\), including determinant-adjusted projection when the arithmetic mean has negative determinant.

The relevant Procrustes machinery is established in [Kabsch’s proper-rotation treatment](https://journals.iucr.org/paper?a15629=), [Umeyama, 1991](https://graphics.stanford.edu/courses/cs164-09-spring/Handouts/paper_Umeyama.pdf), and this [NIST algebraic treatment](https://www.nist.gov/publications/purely-algebraic-justification-kabsch-umeyama-algorithm).

Let \(M=U\Sigma V^\top\) be an SVD, and let \(s\in\{-1,+1\}\) be the desired determinant. Then

\[
Q_s=
U\operatorname{diag}(1,1,s\det(UV^\top))V^\top.
\]

Obtain \(s\) from the sample determinant majority.

In the proposed dual context, the determinant of even one sample identifies \(s\) perfectly.

A sender observing the latent context can also communicate its handedness using one bit.

The numerical witness illustrates a known constraint mismatch. The finite-\(K\) monotonicity calculation adds a useful teaching example but offers little mechanism novelty.

### 2.38 Real data

[Princeton ModelNet](https://modelnet.cs.princeton.edu/download.html) describes ModelNet10 as a cleaned, manually orientation-aligned CAD subset.

It does not establish naturally occurring posterior uncertainty concentrated on the three specified half-turns. It also does not supply a natural distribution over legitimate mirrored transformations.

Creating such ambiguity artificially would largely reproduce the mathematical construction.

For an application where handedness must be preserved, the correct output domain can often be specified directly.

**Verdict:** Kill. A signed Procrustes baseline resolves the submitted problem exactly.

---

## Blind-7 — Correlated erasure banks for distributed inference

**Score 16/40 — `DEFER_NEEDS_REDESIGN`**

### 2.39 Missing assumptions

The reported numbers require:

- Independent fair source bits in the complementary context.
- A fair target bit in the redundant context.
- Uniform independent \(X,H\).
- Source-independent erasures.
- \(Z\) independent of \(W\).
- A fixed opportunity-to-sensor mapping, with opportunity \(i\) in each bank carrying sensor \(i\).
- Nonadaptive transmission masks with no uncharged acknowledgments.
- Silent or missing transmissions carrying no additional source information.

I verified the intended model first. I then tested the consequences of removing the unexpressed bank-independence condition.

### 2.40 Bank statistics

For \(C=(Z,Z,Z)\),

\[
P(|C|=0)=P(|C|=3)=\frac12.
\]

For \(D=W\),

\[
P(|D|=1)=P(|D|=2)=\frac12.
\]

In particular,

\[
\boxed{P(|D|=0)=P(|D|=3)=0.}
\]

Each opportunity succeeds with probability \(1/2\).

Each pair of C-bank indicators has correlation \(+1\). Each pair of D-bank indicators has correlation

\[
\frac{1/6-1/4}{1/4}=-\frac13.
\]

The two individual banks have different delivered-count distributions despite identical marginal success rates.

Under independence, their combined six-opportunity delivery count takes values \(1,2,4,5\), each with probability \(1/4\). Swapping banks preserves that aggregate distribution.

### 2.41 Exact three-transmission enumeration

For any fixed mask \(m\),

\[
L_{\rm Comp}(m)
=\frac12P(\text{at least one sensor missing}),
\]

\[
L_{\rm Red}(m)
=\frac12P(\text{all transmissions missing}).
\]

The number of admissible masks is

\[
\sum_{k=0}^{3}\binom6k=42.
\]

I enumerated each mask over all 12 equiprobable combinations of \(Z,W\).

For a fixed assignment of physical banks to \(C,D\), the result is:

| Complementary error | Mask count | Redundant error | Mask count |
|---:|---:|---:|---:|
| \(1/4\) | 1 | \(0\) | 1 |
| \(3/8\) | 3 | \(1/24\) | 9 |
| \(11/24\) | 3 | \(1/12\) | 3 |
| \(1/2\) | 35 | \(1/8\) | 18 |
| | | \(1/4\) | 10 |
| | | \(1/2\) | 1 |

The unique complementary optimum is all three C opportunities. The unique redundant optimum is all three D opportunities.

Therefore,

\[
\boxed{L_{\rm joint}=\frac12\left(\frac14+0\right)=\frac18.}
\]

### 2.42 Additive selection over 42 masks

The two unique optimal masks alternate across the four \(X,H\) contexts.

Exactly as in Blind-4, their additive score difference cannot realize the alternating strict preference pattern.

The smallest nonzero cell regret is \(1/24\), from the redundant context.

Therefore,

\[
L_{\rm additive,42}\ge
\frac18+\frac1{96}=\frac{13}{96}.
\]

This is tight.

Let physical bank A be C when \(H=0\). Give mask A zero score. Give mask B source scores \(0,-4\) for Comp, Red, and channel scores \(-1,2\). Give a mixed mask consisting of one A and two B opportunities source scores \(-9,1\) and channel scores \(0,-8\).

The resulting winners are

\[
\begin{array}{c|cc}
 &H=0&H=1\\\hline
{\rm Comp}&A&B\\
{\rm Red}&\text{mixed}&A
\end{array}
\]

and the mixed mask incurs exactly \(1/24\) redundant error.

Thus,

\[
\boxed{L_{\rm additive,42}=0.1354166667.}
\]

### 2.43 Five-data enumeration

There are 63 masks containing at most five opportunities.

Additional source transmissions cannot harm either task under the adopted erasure model, so it suffices analytically to inspect the six masks omitting exactly one opportunity.

Every such mask is of one of two types.

| Five-data selection | Comp error | Red error | Mean across tasks |
|---|---:|---:|---:|
| All C and two D | \(1/4\) | \(1/24\) | \(7/48\) |
| All D and two C | \(3/8\) | \(0\) | \(3/16\) |

For all C plus two D, complementary recovery requires \(Z=1\). In the redundant task, failure requires \(Z=0\) and the selected two D opportunities both unsuccessful. Its probability is

\[
\frac12\cdot\frac16=\frac1{12}.
\]

Multiplying by the \(1/2\) guessing error gives \(1/24\).

For all D plus two C, complementary recovery requires \(Z=1\) and success of the D opportunity corresponding to the missing C sensor. Recovery probability is \(1/4\), yielding error \(3/8\).

The channel-only optimum is consequently

\[
\boxed{L_{\rm channel,5}=\frac7{48}=0.1458333333.}
\]

A source-only scheduler averages over the unknown bank assignment:

\[
L_{\rm Comp,5}=\frac5{16},
\qquad
L_{\rm Red,5}=\frac1{48}.
\]

Therefore,

\[
\boxed{L_{\rm source,5}=\frac16.}
\]

The independent-bank arithmetic passes completely.

### 2.44 Fatal missing joint-distribution condition

The proposed marginal laws alone do not establish these results.

Keep \(W\) uniform over the six stated outcomes, but define

\[
P(Z=1\mid W)=
\begin{cases}
1,&W=001,\\
1/4,&W\in\{010,100\},\\
1/2,&|W|=2.
\end{cases}
\]

This coupling preserves:

- \(P(Z=1)=1/2\).
- Every C-bank and D-bank marginal.
- Both individual bank count distributions.
- The combined count distribution \(1,2,4,5\), each with probability \(1/4\).

Now transmit all three C opportunities and the first two D opportunities.

If the first two D opportunities both fail, \(W=001\), which guarantees \(Z=1\).

Redundant error is therefore zero.

Complementary error remains \(1/4\).

The unpaid five-data channel-only policy achieves

\[
\boxed{L_{\rm channel,5}=\frac18=L_{\rm joint}.}
\]

Moreover, a mixed mask containing one C transmission and those same two D transmissions achieves zero redundant error, destroying the three-transmission uniqueness argument.

**The stated aggregate matching conditions cannot support the claimed theorem.** Explicit cross-bank independence, or suitable conditional-probability restrictions, is indispensable.

### 2.45 The real-data complementarity statistic is insufficient

Let \(V(S)\) be the operational value of receiving sensor subset \(S\).

The bank preference is governed by

\[
\begin{aligned}
6\big(E[V(C)]-E[V(D)]\big)
={}&3V(\varnothing)+3V(123)\\
&-\sum_iV(i)-\sum_{i<j}V(ij).
\end{aligned}
\]

The submitted statistic

\[
\Delta=V(123)-\sum_iV(i)
\]

omits every pairwise value. Its sign alone cannot determine which bank is better.

For example, consider a normalized monotone value function with \(V(\varnothing)=0\), all singleton values equal to \(0.2\), and all pair and triple values equal to one.

Then

\[
\Delta=0.4>0,
\]

but

\[
E[V(C)]-E[V(D)]
=\frac{3-0.6-3}{6}=-0.1.
\]

The negatively correlated bank is preferable.

Any real-data study must estimate the complete eight-subset value function for each relevant context.

### 2.46 Prior art, coding and observability

The conceptual mechanism is well established in dependent-system reliability, correlation-robust stochastic optimization and sensor complementarity.

Relevant references include [Agrawal et al., correlation-robust optimization](https://arxiv.org/abs/0902.1792) and [Krause and Guestrin’s nonmyopic value-of-information analysis](https://www.graphics.stanford.edu/courses/cs321-07-fall/Private/Readings/guestrin-uai2005.pdf), which includes the failure of submodularity under complementary information.

The optimal selector itself is a one-bit XOR-type function of task context and bank assignment, implementing a four-cell lookup.

A further problem is the assumed perfect channel calibration. If the wrong bank is selected with probability \(\epsilon\), the joint policy suffers

\[
L_{\rm joint}(\epsilon)=\frac18+\frac{\epsilon}{4}.
\]

It loses its advantage over the original unpaid five-data channel-only benchmark once

\[
\epsilon\ge\frac1{12}=8.33\%.
\]

The communication contract provides no physical calibration observation model establishing such accuracy.

Equal-budget parity and erasure coding deserve explicit attention. Centralized XOR coding can be extremely effective if an encoder can observe all source symbols. Here, the isolation constraint prevents cross-sensor parity generation without extra communication. A fair comparison must charge those exchanges and every Reed–Solomon symbol, grant and index.

Neither silently granting centralized access nor silently excluding feasible distributed codes would be defensible.

### 2.47 Real data and power

[UCI PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2%2Bphysical%2Bactivity%2Bmonitoring) confirms nine participants wearing three IMUs with a listed archive size of 656.3 MB.

With nine independent people, even a simple two-sided exact sign test needs at least eight of nine participant effects in the same direction to obtain \(p<0.05\):

\[
2\frac{\binom98+\binom99}{2^9}
=0.0390625.
\]

This does not make a strong result impossible. It severely limits credible investigation of heterogeneous task-dependent bank reversals.

The dataset also lacks measured bank-level transmission outcomes. A synthetic erasure model could test conditional inference utility, but would establish little about physical channel feasibility.

**Verdict:** Repair the joint channel model and establish real opposite-signed bank preferences before considering a pilot.

---

# 3. Phase-4 admission and quantitative reopening gates

## 3.1 Pilot contracts

**No candidate receives a Stage-1 through Stage-4 pilot contract.**

No candidate meets both conditions of the admission rule. The highest score is 26/40, and every submission has a material unresolved novelty, baseline or empirical-validity problem.

| Admission requirement | Candidates clearing it |
|---|---|
| Score at least 28/40 | None |
| No unresolved fatal flaw and score at least 28/40 | None |
| Authorized Phase-4 pilots | **0** |
| Authorized dataset download budget | **0 bytes** |
| Authorized GPU budget | **0 minutes** |

## 3.2 Binding reopening gates

The following are my proposed quantitative thresholds for reconsideration. They are review recommendations, not existing empirical findings. Meeting them would reopen assessment without automatically authorizing an experiment.

For any empirical reopening evidence, improvements should be evaluated on paired independent source units, using a one-sided 95% cluster-bootstrap lower confidence bound with 10,000 resamples. Windows, repeated channel trials, posterior samples and repeated candidate generations belong inside their parent cluster.

| Candidate | Minimum evidence required to reopen |
|---|---|
| **Blind-1** | At least 200 independent development meters. At exactly 152 serialized bits, demonstrate a **≥3 pp** pair-error advantage over the strongest source-adaptive exact-\(Q_1\) codec and **≥1 pp** over the best direct replay or permutation codec under a predeclared \(Q_1\) error constraint of at most 5%. Require a positive lower confidence bound against both. |
| **Blind-2** | At least 40 independent viewers and two independently measured network conditions. Match conditional mean delay within 1% and both reliability probabilities within 1 pp. Demonstrate **≥1 pp** loss improvement over the full additive class on unseen trajectories, and show that removing actual arrival-time dependence eliminates at least 75% of the gain. The membership and lookup implementations must be included as exact reference policies. |
| **Blind-3** | Introduce a mechanism mathematically inequivalent to the Forster Jacobian. At 128 serialized bits and equal integration work, establish **≥20%** reduction in 95th-percentile angular error against an optimized quantized Jacobian, with at least 30 independent trajectories and a uniform error certificate at least as strong as \(0.40^\circ\). |
| **Blind-4** | Establish measured startup, continuation and buffering costs. Demonstrate **≥0.5 pp** higher-jitter advantage and **≥0.25 pp** additive-policy advantage across at least 50 independent speakers. Both must retain their signs under ±25% startup-cost perturbations and under the least expensive physically available buffer. |
| **Blind-5** | Use at least 100 independent tasks with measured per-draw pass probabilities between 5% and 50%. Introduce a policy producing **≥3 pp** lower silent error than launch-order priority and behavioral MBR at matched worker-time, with success probability and deadline completion each within 1 pp. Establish the communication constraint driving the race. |
| **Blind-6** | Establish a naturally occurring mixed-handedness task with at least 100 independent objects, including at least 20 genuine ambiguous cases. Demonstrate a **≥2 pp** functional advantage over signed Procrustes with determinant voting, at identical communication cost, without increasing squared geometric distortion by more than 2%. |
| **Blind-7** | Specify the complete joint erasure law, including cross-bank dependence. Establish two real contexts with opposite bank-value differences of magnitude **≥3 pp**, computed from all eight sensor subsets, across at least 30 independent participants. Require calibration error below 5% and a **≥1 pp** advantage over the strongest physically feasible equal-cost coding or five-data scheduler. |

These thresholds intentionally exclude demonstrations whose only improvement is over a prohibited interaction class while an equally cheap joint lookup exactly duplicates the proposed policy.

---

# 4. Final research disposition

| Priority | Candidate | Research asset worth retaining |
|---:|---|---|
| 1 | Blind-1 | Finite-frame adversarial separation between exact range-query sufficiency and approximate ranking. |
| 2 | Blind-2 | Tight assignment obstruction for additive selection with multiple equivalent optimal actions. |
| 3 | Blind-4 | Exact decision-theoretic example showing the insufficiency of mean delay and deadline probability. |
| 4 | Blind-7 | Explicit mask enumeration, conditional on a repaired joint channel model. |
| 5 | Blind-3 | Compact trajectory witness and certified finite-bit approximation of established preintegration. |
| 6 | Blind-5 | Illustrative closed-form example of execution-time selection bias. |
| 7 | Blind-6 | Closed-form finite-sample demonstration of a classical orthogonal projection failure. |

**Final recommendation: advance none.** Blind-1 warrants the first redesign effort, followed by Blind-2 if the program values theoretical results independently of pilot readiness. The remaining submissions should face their specified reopening gates before receiving experimental resources.