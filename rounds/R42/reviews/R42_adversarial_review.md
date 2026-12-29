# Round 42 — Independent hostile blind review

## 1. Executive decision

**ONE ADVANCE — Blind-7.**

**Blind-5 is the strongest deferred mathematical result.** Its sharp six-bit theorem survives independent verification. Its proposed Dry Bean experiment fails the scientific-substance requirement because the reference relationship, semantic grades, and downstream workload are all manufactured.

**Blind-2 contains a material mathematical error.** Its published accuracy, adaptive decision-tree results, and residual comparison do not follow from its stated exact-vector objective.

Blind-1 contains a false secondary competitor bound, although its principal progressive separation survives.

I performed the numerical checks using in-memory `python3 -B` processes operating in `/tmp`, including an independent 11-million-state dynamic program. I consulted public repository metadata and relevant literature for external factual checks. **No datasets were downloaded, no empirical experiments were conducted, and no files were modified.**

### Scorecard

| Candidate | Math /10 | NonTriv /10 | Headroom /10 | Falsif /10 | Total /40 | Decision |
|---|---:|---:|---:|---:|---:|---|
| Blind-1 — Holonomy | 7 | 7 | 4 | 6 | **24** | DEFER |
| Blind-2 — Hall obstruction | 4 | 5 | 2 | 5 | **16** | KILL |
| Blind-3 — Three-way interaction | 9 | 3 | 2 | 5 | **19** | KILL |
| Blind-4 — Winner selection | 9 | 4 | 2 | 5 | **20** | KILL |
| Blind-5 — Correlated failure domains | 10 | 8 | 3 | 6 | **27** | DEFER |
| Blind-6 — Experimental design | 10 | 3 | 1 | 4 | **18** | KILL |
| Blind-7 — Deliberate collisions | 10 | 8 | 5 | 9 | **32** | **ADVANCE** |

The authorization for Blind-7 covers a CPU-only falsification pilot of the communication mechanism. It does not authorize a claim of neural-network superiority, a full dissertation commitment, or a dataset download before the preregistration is committed.

---

# 2. Deep hostile audit

## Independent verification protocol

I independently implemented the following checks.

- Integer Walsh transforms and full route enumeration.
- Hall-deficiency enumeration, special-panel codebook searches, and exact posterior decision-tree optimization.
- Exhaustive Boolean decision-tree optimization over all applicable raw-bit subcubes.
- Complete finite-state likelihood and intervention calculations.
- Erasure-code injectivity and physical-slot accounting.
- Shared-description cardinality bounds and explicit attaining encoders.
- Exhaustive enumeration of the 16,384 feedback assignments.
- Exact integer rejection boundaries for paired binomial tests, followed by numerical evaluation of both alternative tails and the unconditional discordance mixture.

Reported power values are design calculations. They establish neither empirical discordance nor empirical effect size.

---

## Blind-1 — Galaxy10 SDSS line-field holonomy

**Decision — DEFER, 24/40.**

### A. Walsh witness verified

Expanding the five-bit columns periodically, with the least significant coordinate first, produces

\[
D_8=(0,239,247,57,90,132),
\]

\[
D_{16}=(0,48623,57079,59193,27482,4228).
\]

I transformed the indicator functions of these sets directly.

| Quantity | \(d=8\) | \(d=16\) |
|---|---:|---:|
| Route count | 256 | 65,536 |
| Nonzero elementary marginal biases | 0 | 0 |
| Nonzero translation symmetries | 0 | 0 |
| \(\mathbb E|\lambda|\) | \(5/16\) | \(5/16\) |
| \(\mathbb E\lambda^2\) | \(1/6\) | \(1/6\) |
| Non-tied route fraction | \(11/16\) | \(11/16\) |
| Maximum coherent correlation | \(1/6\) | \(1/6\) |
| Nonzero inverse-transform coefficients of the zero-tie sign function | 32 | 32 |

The complete histograms of \(6\lambda\) are

| \(6\lambda\) | 8-dimensional count | 16-dimensional count |
|---:|---:|---:|
| −4 | 8 | 2,048 |
| −2 | 40 | 10,240 |
| 0 | 80 | 20,480 |
| 2 | 80 | 20,480 |
| 4 | 40 | 10,240 |
| 6 | 8 | 2,048 |

The elementary ambiguity and joint-information phenomenon is genuine.

The two families contain \(2^{24}=16,777,216\) center pairs. The unordered candidate sets identify their centers uniquely.

The relevant-family accuracies are correctly stated.

\[
A_{\mathrm{joint}}=65.625\%,\qquad
A_{\mathrm{coherent}}=58.333333\%.
\]

### B. Principal progressive theorem verified

The key argument survives scrutiny.

For a fixed decoder, Walsh orthogonality gives the stated squared-norm constraint. For a mother representation having \(n\) output symbols,

\[
\begin{aligned}
\mathbb E|f_Z(U)g_Z(V)|
&\le \sqrt{\frac1{mn}
\sum_z\sum_{u,v}f_z(u)^2g_z(v)^2}\\
&\le \frac{S}{\sqrt m}.
\end{aligned}
\]

The low-grant large-family correlation is separately bounded by

\[
\sqrt{mS/n}.
\]

Combining the two grant-specific small-family decoders through their average preserves the norm constraint. The proposed inequality then applies to that average and the high-grant large-family decoder.

My numerical results are

\[
A_P=\frac{75819}{131072}
=0.578453063965,
\]

\[
A_{\mathrm{prog}}\le0.561891475248.
\]

Thus

\[
\boxed{\Delta_{\mathrm{prog}}\ge1.656158872\text{ pp}}.
\]

The marginal-only accuracy is \(50.0656128\%\).

The relevant wire totals are correctly charged at 9 and 17 bits, averaging 13 bits.

### C. Material error in the coherent-field comparison

**The reported rate-specific coherent ceiling of 54.2447% is false under the stated arbitrary coherent-reconstruction class.**

I constructed a coherent rate-specific code reaching

\[
\boxed{\frac{71297}{131072}=54.3952942\%}.
\]

Here is a reproducible counterexample.

Let \(D=D_8\) and \(E=D_{16}\). Define

\[
L(r)=
\begin{cases}
r&r<16,\\
r+16&r\ge16.
\end{cases}
\]

The 32 sets \(L(r)\oplus D\), for \(0\le r<32\), are pairwise disjoint. This was checked by enumeration.

Use the following coherent reconstruction pairs.

- Low grant, 256 messages: \((z,z\ll5)\).
- High grant, 65,536 messages: \((L(z\bmod32),z)\).

For each source pair, select the message maximizing the workload-weighted number of reconstructed centers that belong to the corresponding candidate sets.

The high-rate decoder can always hit a large-family candidate, with six available message choices. Their small-family reconstructions cover 36 distinct small-family centers.

The low-rate decoder can always hit a small-family candidate. Exactly \(256\times6=1,536\) large-family centers additionally have a matching reconstruction opportunity.

The resulting weighted correlation sums are

\[
R_L=\frac{16777}{98304},\qquad
R_H=\frac{137}{384}.
\]

Consequently,

\[
A=\frac12+\frac{R_L+R_H}{12}
=0.543952941895.
\]

Every output is a coherent character. The construction uses the permitted payload lengths.

This invalidates that secondary certificate. It leaves the stronger progressive ceiling and the principal 1.6562-point residual intact.

The single-candidate observation case is different. Its conditional spectrum is \(\lambda^2\). I verified its fourth moment,

\[
\mathbb E\lambda^4=\frac2{27},
\]

and the nonzero-shift autocorrelation ceiling \(1/18\). A separate positive-part bound using these quantities gives an overall ceiling of approximately \(54.2409\%\), consistent with the dossier’s single-candidate number. The coherent and sampled-observation arguments should be separated.

### D. Intervention verified

| Quantity | 8-cycle family | 16-cycle family |
|---|---:|---:|
| Nonidentity probability | \(1/2\) | \(1/2\) |
| Conditional changed non-tied decisions | \(3/8\) | \(11/32\) |
| Conditional accuracy loss | \(1/6\) | \(5/32\) |

The four-increment geometry has six zero-net-rotation sequences and two same-direction half-turn sequences.

The overall knockout quantities reproduce exactly.

\[
P(\text{changed non-tied decision})=\frac{17}{192},
\]

\[
\Delta_{\mathrm{KO}}=\frac{23}{576}
=3.9930556\text{ pp}.
\]

This verifies mechanism sensitivity. It does not establish a competitive advantage of 3.993 points.

### E. Lethal omitted competitor

An ordinary rate-specific **task-aware vector quantizer** can store the response templates

\[
r_t(q)=(-1)^{q^\top t}\operatorname{sign}\lambda(q).
\]

Its low codebook contains 256 small-family templates and its high codebook contains 65,536 large-family templates.

Nearest-response assignment reproduces the proposal exactly on the witness.

Therefore, the theorem establishes a separation from coherent reconstruction and a restricted common mother representation. It establishes **zero guaranteed gain over rate-specific response VQ**.

A conventional image or feature VQ might also outperform the proposed abstraction on actual galaxies. There is no legitimate numerical conclusion about that competition before data access.

### F. Scientific-substance audit

The [official Galaxy10 SDSS record](https://zenodo.org/records/10844811) documents 21,785 images at \(69\times69\) resolution, with three astronomical bands and a 210.2 MB file.

The proposal’s most serious problem is the relationship between the constructed ambiguity distribution and those images.

Six multiscale, multiband structure-tensor estimates are correlated observations of the same object. There is no demonstrated reason to interpret them as six equiprobable latent physical fields. A uniformly sampled processing view is a synthetic target.

As an illustrative independence calculation, six fair binary observations have probability \(20/64\) of a balanced three-versus-three split. Independent balance across eight and sixteen coordinates would occur with probabilities

\[
(20/64)^8=9.095\times10^{-5},
\]

\[
(20/64)^{16}=8.272\times10^{-9}.
\]

These numbers are **not estimates for Galaxy10**. Correlated coordinates can substantially change them. They demonstrate how special the analytical construction is.

The required empirical distinction is between:

- Stable, physically meaningful posterior disagreement.
- Structurally coherent estimates with little route ambiguity.
- Unstable eigenvectors and near-orthogonal edges producing numerical sign changes.

The last mechanism could generate impressive intervention counts without establishing useful semantic uncertainty.

The proposed 19,000-image processing workload is correctly calculated at 542,754,000 spatial-band-scale evaluations. The 840-second CPU allowance is unbenchmarked.

### G. Statistical verification

The actionable fraction \(11/32\), design conditional gain \(4.65455\%\), and certified conditional residual \(4.81792\%\) reproduce.

| Discordance | Exact power, \(N=16,000,\delta=.016\) |
|---:|---:|
| .25 | 98.0980% |
| .50 | 81.3664% |
| .60 | 73.9838% |
| .75 | 64.3574% |

**Disposition.** Preserve the theorem. Repair the coherent bound and establish a meaningful physical uncertainty target before reconsidering an empirical advance.

---

## Blind-2 — Legal Case Reports and Hall obstruction

**Decision — KILL, 16/40.**

### A. Pasch incidence trade verified

I enumerated all relevant Hall subsets, treating repeated requirements as independent demand vertices.

Both incidence matrices have requirement degrees

\[
(2,2,2,2,2,2,6),
\]

and passage degrees

\[
(4,4,4,4,1,1).
\]

All 21 pairwise overlap counts agree.

| Request | \(B_0\) maximum matching | \(B_1\) maximum matching |
|---|---:|---:|
| ABCDEFG | 5 | 5 |
| AABCG | 5 | 4 |
| ABBCG | 5 | 4 |
| ABCCG | 5 | 4 |
| AABDG | 4 | 5 |
| ABBDG | 4 | 5 |
| ABDDG | 4 | 5 |

The relevant five-slot requests have access to all six passages. Proper-subset deficiency causes the failure.

The incidence trade is legitimate and demonstrates the insufficiency of singleton and pairwise evidence statistics.

The larger witness dimensions also reproduce.

\[
420\times360,\qquad
25\cdot4^{13}=1,677,721,600.
\]

### B. Special-panel merger table verified

The ten possible mergers give the following private-request losses.

| Merged patterns | Private-task error |
|---|---:|
| A, B | 13.60% |
| A, C | 17.64% |
| A, D | 19.60% |
| **A, AB** | **1.26%** |
| B, C | 12.42% |
| B, D | 13.80% |
| B, AB | 12.80% |
| C, D | 17.64% |
| C, AB | 18.00% |
| D, AB | 20.00% |

Thus the stated optimum figures are correct.

| Objective | Accuracy |
|---|---:|
| Best private mapping among exact-source-optimal mergers | 87.58% |
| Hamming-optimal merger | 87.20% |
| Workload-optimal merger | 98.74% |

I also searched all 16 possible binary reconstruction vectors for the truncated Hamming objective. Its minimum distortions are exactly

\[
(2,\ 1.17,\ .77,\ .41,\ .20,\ 0).
\]

### C. Fatal error in the unserved prior

For an ordinary panel with uniformly distributed failure location, suppose the receiver requests A and B.

The requested two-bit failure vector has probabilities

\[
P(00)=\frac12,\qquad
P(10)=P(01)=\frac14.
\]

The maximum exact-vector success probability is therefore

\[
\boxed{\frac12}.
\]

The dossier uses \(3/4\), which is the accuracy of predicting the status of one unobserved test individually.

The special-panel prior is also incorrect.

| Private pair | Maximum posterior answer mass |
|---|---:|
| AB | .38 |
| AC | .42 |
| AD | .42 |
| BC | .41 |
| BD | .41 |
| CD | .62 |

Weighting those masses by the specified workload gives

\[
\boxed{P_{\mathrm{special}}=\frac{1207}{2500}=.4828}.
\]

The correct family priors are

\[
P_U=\frac{1207}{40000}=.030175,
\]

\[
P_V=\frac{1207}{1280000}=.00094296875.
\]

The resulting proposed accuracy is

\[
\boxed{A_P=.499043489583}.
\]

The published \(54.0481982\%\) overstates exact-vector accuracy by **4.14385 percentage points**.

### D. Independent 11-million-state decision-tree verification

I independently constructed the integer-mass dynamic program.

For an ordinary panel with \(r\) remaining possible failure locations, the exact stopping accuracies are

| Remaining locations | Exact posterior stopping accuracy |
|---:|---:|
| 1 | 1 |
| 2 | \(7/12\) |
| 3 | \(1/2\) |
| 4 | \(1/2\) |

For two remaining possibilities, one of the six private pairs cannot distinguish the locations. This is the state that required correction in my initial calculation.

I checked every nonempty ordinary-panel posterior support and every reachable special-panel support.

The resulting family-state spaces contain 630 and 3,960 states. Evaluating the two budgets reached **11,030,602 distinct combined DP states**, exactly matching the submitted state count.

The optimal values disagree materially.

| Payload | Dossier | Independently verified |
|---|---:|---:|
| 10 bits | 34.235735% | **22.750110%** |
| 20 bits | 63.267263% | **40.808199%** |
| Average | 48.751499% | **31.779154%** |

The exact rational optima are

\[
V_{10}=\frac{178914145343}{786432000000},
\]

\[
V_{20}=\frac{20539439028767}{50331648000000}.
\]

These values are tight for the specified adaptive individual-test probing family. Arbitrary source-code partitions remain substantially more powerful.

The matching state count is evidence that the combinatorial state abstraction was plausible. It does not validate the submitted terminal utility.

### E. Universal progressive bound survives

The list-intersection bounds reproduce.

\[
D_{\mathrm{ordinary}}=\frac76,\qquad
D_{\mathrm{special}}=\frac{2517}{1250}.
\]

Direct maximization over individual-panel decoder tables actually gives slightly tighter squared-norm maxima of \(13/12\) and \(5033/2500\), respectively. The submitted looser list bounds remain valid.

The resulting quantities are

\[
c=.143964907614,\qquad e=.081327387078,
\]

\[
\boxed{A_{\mathrm{prog}}\le.408430764897}.
\]

Thus the corrected proposed codec retains a substantial separation from the specified common mother representation.

Correcting the unserved priors changes the simpler reconstruction comparisons.

| Codec | Low grant | High grant | Overall |
|---|---:|---:|---:|
| Direct-answer tree | 22.7501% | 40.8082% | 31.7792% |
| Stated exact-source merger implementation | 29.2562% | 59.3925% | 44.3243% |
| Stated Hamming merger implementation | 29.1295% | 59.1392% | 44.1343% |
| Workload-optimal merger | 32.9762% | 66.8325% | 49.9043% |

The originally claimed 4.5645-point portfolio residual is invalid. The displayed corrected merger implementations differ by 5.58 points overall. This is not a renewed unrestricted portfolio certificate.

### F. The decisive collapse

The proposed encoder solves a standard four-codeword task-aware lossy compression problem.

Define

\[
d(x,c)=
\sum_q\pi(q)\mathbf1[x\cap q\ne c\cap q].
\]

Then solve

\[
\min_{|\mathcal C|\le4}
\sum_x p(x)\min_{c\in\mathcal C}d(x,c).
\]

There are five states and four symbols. Enumerating the ten mergers solves the problem.

**A conventional workload-aware VQ reproduces the entire special-panel advantage exactly.**

Hall’s theorem supplies an interesting upstream feature extractor. The proposed compression mechanism itself has no demonstrated separation from ordinary task-aware source coding.

### G. Intervention, dataset, and power

The ordinary-panel swap changes five of six private-pair answers. Its overall actionable probability and knockout loss are correct.

\[
p=\frac5{12},\qquad
\Delta_{\mathrm{KO}}=\frac{4937}{12000}.
\]

The wire totals are 11 and 21 bits, averaging 16.

The published computational arithmetic is also correct.

- 1,420,800 passages.
- 38,191,104,000 dense multiply-accumulates.
- 666,000 matching evaluations.
- 133,200,000 capped adjacency inspections.

The [UCI Legal Case Reports release](https://archive.ics.uci.edu/dataset/239/legal+case+reports) contains 4,000 cases and summarization and citation-related annotations. It provides no direct ground truth for the proposed evidence-allocation shortage.

Similarity thresholds, vocabulary selection, passage segmentation, and candidate-neighborhood caps can manufacture scarcity. A proper Hall deficiency in that constructed graph need not correspond to a meaningful shortage of independent legal evidence.

| Discordance | Exact power, \(N=2,800,\delta=.045\) |
|---:|---:|
| .25 | 99.7341% |
| .50 | 91.6945% |
| .60 | 86.2668% |
| .70 | 80.6612% |
| .75 | 77.9291% |

These powers reproduce the chosen hypothetical effect. The corrected audit removes the original justification for treating that effect as a certified residual.

**Disposition.** Kill the submitted proposal. Preserve the Pasch counterexample as a useful mathematical observation.

---

## Blind-3 — Rice and irreducible three-way evidence

**Decision — KILL, 19/40.**

### A. Exact witness verified

I reconstructed all 64 orientations from the supplied hexadecimal mask and enumerated the full 6,144-state law, using the conditionally independent symmetric cue channels implicit in the likelihood formula.

| Quantity | Independent result |
|---|---:|
| Raw sign-context patterns | 512 |
| Context count | 64 |
| Distinct signatures per coarse module | 8, 8, 8 |
| Pairwise label-margin violations | 0 |
| Refinement dominance threshold | \(77/89\) |
| Copy / lower-order direct cue accuracy | 62.0000% |
| Proposed accuracy | 85.2000% |
| Structured comparator accuracy | 83.56875% |
| Residual | **1.63125 pp** |

The three factorizations of the orientation tensor each have minimum Hamming discrepancy \(18/64\).

The quadratic-score obstruction is valid. A degree-two score has zero parity contrast on a three-sign cube. With an incorrectly oriented cubic term, the classifier must make a sign error somewhere. It can place that error on a weak-cue conflict.

The resulting regret is

\[
.8\frac{18}{64}\frac{2(.84-.55)}8
=.0163125.
\]

The 24-leaf dynamic program over all \(3^9=19,683\) subcubes yields exactly 174 minimum errors.

### B. Intervention and wire verified

The checkerboard perturbations preserve the required lower-order margins. Their supports are disjoint, so the Gram matrix has rank 64.

All 64 blocks have equal decision-changing mass.

\[
D_{\mathrm{eff}}=64,\qquad
P(\text{decision changes})=.3728.
\]

The report widths sum to 11 source bits and five parity bits. I checked all 104 individual report-word and single-erasure combinations. Recovery is exact.

The delivered-information genie correctly dominates alternative parity arrangements within the frozen module contract.

### C. Paired statistics verified

\[
w=.0212625,\qquad l=.00495,\qquad d=.0262125.
\]

At 1,600 test grains, the expected number of discordances is 41.94.

| Test | Exact power |
|---|---:|
| \(\alpha=.05\) | 98.3863% |
| \(\alpha=.05/3\) | 95.6238% |

The conditional regret is 2.0390625 points, and the restricted comparator’s actionable error is 18.0390625%.

### D. Lethal unrestricted receiver

The witness Bayes receiver can be written as

\[
\hat Y=
\begin{cases}
R,&R\text{ received},\\
s[c_1,c_2,c_3]u_1u_2u_3,&R\text{ erased}.
\end{cases}
\]

The learned orientation component requires **64 binary entries**.

A complete coarse-label lookup has 512 entries. Including the weak cue gives 1,024 erased-refinement observation states.

The direct lookup implements the exact proposed decision. No additional communication is necessary.

The 24-leaf tree is an artificially capacity-limited adversary. It cannot certify superiority over a regularized table, tree ensemble, or ordinary nonlinear classifier.

### E. Scientific-substance failure

The [UCI Rice dataset](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik) contains 3,810 grains and seven morphological features extracted from individual grain images.

The proposed separate sensor ports are invented by partitioning centrally available tabular descriptors.

The source does not supply independent physical modules, separate transmission constraints, or a naturally occurring refinement outage.

The 1,800 training grains provide an average of only 3.52 observations per coarse configuration under hypothetical uniform occupancy. The appropriate empirical question would largely concern regularization of a sparse contingency table.

A GBDT or MLP is not guaranteed to win before testing. The exact lookup equivalence already removes the claimed representational necessity.

**Disposition.** Kill. The mathematical example is a valid demonstration of parity dependence. The proposed Rice experiment is an artificial distributed-classification proxy.

---

## Blind-4 — Online Shoppers and competing-risks selection

**Decision — KILL, 20/40.**

### A. Exact witness verified

I reconstructed the 16-row orientation matrix from the eight masks and their complements, enumerating 12,288 underlying source, cue, and channel cases.

| Quantity | Independent result |
|---|---:|
| Balanced rows and columns | All |
| Candidate marginal violations | 0 |
| Unordered-score distribution violations | 0 |
| Native winner outcomes | 34 |
| Distinct required winner signatures | 33 |
| Distinct context signatures | 16 |
| Refinement threshold | \(6/7\) |
| Proposed accuracy | 74.0000% |
| Strongest stated structured accuracy | 70.0000% |
| Residual | **4.0000 pp** |

The 64 checkerboard blocks exist. Every block contains an additive-score obstruction, and the lower-order competitor can place its forced error on a cue-conflict cell.

The informative erasure-conditioned mixture has mass \(.4\).

\[
\Delta=.4\cdot\frac14\cdot2(.8-.6)=.04.
\]

### B. Additional competitor searches verified

The exhaustive search over 242 binary rank rules with at most two switches gives minimum errors per context

\[
(4,4,4,4,4,4,5,5,6,6,5,5,4,4,4,4).
\]

The best separable sign model makes 72 errors out of 256, corresponding to 71.875% orientation agreement.

The 24-leaf tree over all \(3^8=6,561\) subcubes also makes 72 errors.

The intervention has rank and effective decision dimension 64. Complete removal changes 17.6% of predictions.

The wire contains 12 source bits and four parity bits. All 536 individual report-word and single-erasure cases recover exactly.

### C. Paired statistics verified

\[
w=.064,\qquad l=.024,\qquad d=.088.
\]

The expected number of discordances among 4,000 independent sessions is 352.

\[
\text{Power}_{.05}=.9999999999941,
\]

\[
\text{Power}_{.05/3}=.9999999998901.
\]

The stated conditional error and gain of 30% and 10% reproduce.

### D. Two independent collapses

**First collapse — direct receiver lookup.**

The informative mechanism is exactly a \(16\times16\) sign table. A direct winner-rank/context histogram or discriminative classifier can learn its observable conditional decision without reconstructing a latent competing-risks model.

This matters particularly because dependent competing mechanisms are generally difficult to identify from winner-only observations.

**Second collapse — same-budget sensor redesign.**

The underlying ordered candidate-score configurations have

\[
16\times2\times2=64
\]

possible combinations.

Therefore, if the source sensor can access both scores before its output is formed, it can transmit the **entire ordered pair in six bits**.

An even simpler implementation sends \(W\), \(I\), and the branch indicator.

The joint receiver learns \(I\) in both branches. The resulting analytical accuracy becomes

\[
.2(.9)+.8(.8)=.82.
\]

That is **82%**, eight percentage points above the proposed selection-aware receiver, with the same report width.

This redesign violates the abstract native-winner-only contract. It is directly relevant to the proposed empirical implementation because the experimenter constructs the winner from two already available duration attributes.

### E. Scientific-substance failure

The [UCI Online Shoppers release](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) contains 12,330 sessions with centrally recorded behavioral attributes. Its negative-class prevalence is approximately 84.5%.

The winner mechanism is imposed after collecting the candidate durations. The experimental setup therefore grants the researcher the exact information required for the lethal source redesign.

The witness’s balanced-label accuracy should not be compared directly with the empirical majority-class accuracy. They describe different distributions.

**Disposition.** Kill. The mechanism needs a genuine native winner-only sensing interface before it warrants reconsideration.

---

## Blind-5 — Dry Bean and correlated failure domains

**Decision — DEFER, 27/40.**

This is the closest rejection.

### A. Physical channel and wire verified

The joint source support contains

\[
16\cdot32^2=16,384
\]

states per object-reference pair and \(268,435,456\) per quartet.

The transmitted budget is correctly accounted for.

| Component | Bits |
|---|---:|
| Two object terminals | 12 |
| Two reference terminals | 18 |
| Profile | 1 |
| **Total** | **31** |

Each data slot succeeds with probability \(1/3\) in both profiles. Exactly ten data bits arrive in every realization, plus the reliable profile bit.

I checked all 48 object-code and 192 reference-code word/missing-position combinations. A systematic three-symbol code with XOR parity is injective under all permitted two-symbol observations.

### B. Adaptive optimum verified

For a delivered object,

\[
F_s=\frac38p_U+\frac58\left(sp_V+\frac{1-s}{32}\right).
\]

The four-bit message constraint gives

\[
p_U+p_V\le\frac{33}{32},\qquad
p_U\le1,\qquad p_V\le\frac12.
\]

The bound is valid because simultaneous correct \(U,V\) decisions identify one source cell, and there are only sixteen received messages.

The objectives expose different extreme points.

| Profile | \(p_U\) | \(p_V\) | Exact conditional utility |
|---|---:|---:|---:|
| Low | 1 | \(1/32\) | \(101/256\) |
| High | \(17/32\) | \(16/32\) | \(131/256\) |

The proposed overall utility is exactly

\[
\boxed{127/512=24.8046875\%}.
\]

### C. Sharp shared-description theorem verified

Every profile-independent six-bit description has at most 64 cells.

Consider the optimal low-profile \(U\) decision and high-profile \(V\) decision derived from that description. Their joint success identifies a particular \((U,V)\) cell.

Consequently,

\[
p_{U,L}+p_{V,H}\le1+\frac{64}{512}.
\]

The two adaptive optima require a sum of \(3/2\).

Giving up one unit of the preferred success probability costs at least

\[
\min\left(\frac38-\frac5{32},\frac58-\frac38\right)
=\frac7{32}.
\]

After averaging the profile and queried-object availability,

\[
\boxed{
\Delta\ge\frac14\frac7{32}
\left(\frac32-\frac98\right)
=\frac{21}{1024}.
}
\]

Randomized encoding and randomized postprocessing cannot improve this optimum. The finite expected-utility problem admits deterministic optimizers, and the cardinality bound applies conditionally to any external randomization.

### D. Attaining shared description verified

I independently enumerated all 512 object states using

\[
x=
\begin{cases}
V,&V<16,\\
U,&V\ge16,
\end{cases}
\]

\[
d=(U-x)\bmod16,\qquad
d'=d\,\mathbf1[d<4].
\]

The shared representation \(W=(x,d')\) takes exactly 64 values.

| Output | Correct \(U\) cells | Correct \(V\) cells |
|---|---:|---:|
| Low, \(x+d'\bmod16\) | 320 | 208 |
| High, \(x\) | 272 | 256 |

The low utility is \(5/16\), and the high utility is \(131/256\).

The full comparison is exact.

| Method | Accuracy |
|---|---:|
| Best adaptive product quantizer | 21.875000% |
| Optimal six-bit shared description | 22.753906% |
| Adaptive representation | 24.804688% |

\[
\boxed{\Delta=21/1024=2.05078125\text{ pp}}.
\]

I found no hidden six-bit counterexample.

### E. Seven-bit and eight-bit challenge

Extending the same construction by retaining \(d<8\) gives an attaining 128-state description.

| Shared-library capacity | Accuracy | Adaptive residual |
|---|---:|---:|
| 6 bits | 22.753906% | 2.050781 pp |
| 7 bits | 23.437500% | 1.367188 pp |
| 8 bits | 24.804688% | **0 pp** |

The seven-bit result is also tight by the same cardinality proof with 128 cells.

Eight bits suffice because the library can retain the pair \((U,T_H)\). Selecting either component after observing the profile completely reproduces adaptive encoding.

This is an important distinction. The mathematical separation concerns a restriction on **retained source-description capacity**. The physical wire itself does not prohibit an encoder from retaining eight bits internally and transmitting six.

A deployment allowing local storage of both four-bit alternatives destroys the residual without spending another radio bit.

### F. Intervention and statistics verified

My full query/reference enumeration gave

\[
P(\text{changed object output})=\frac{15}{64},
\]

\[
\Delta_{\mathrm{swap}}=\frac{225}{4096}
=5.4931641\text{ pp}.
\]

Against the attaining six-bit witness,

\[
p=\frac3{32},\qquad
w=\frac9{256},\qquad
l=\frac{15}{1024}.
\]

The required conditional gain is 21.3333%, the achieved conditional gain is 21.875%, and the baseline conditional error is 82.9102%.

| Power calculation, \(N=3,000\) | Result |
|---|---:|
| Design \(\delta=.020,\alpha=.05\) | 99.8551% |
| Witness effect | 99.9073% |
| Design \(\delta=.020,\alpha=.05/3\) | 99.4454% |

The arithmetic for 524,288 proposed assignment evaluations is correct. Eight CPU minutes is an allocation, with no demonstrated runtime guarantee.

### G. Why I still defer it

The [UCI Dry Bean dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) provides morphology measurements for 13,611 individual bean specimens across seven varieties.

A legitimate scientific question exists here. Attribute dependence can change the optimal shared-description tradeoff. A cheap empirical distribution calculation could show that correlation collapses a uniform-source theorem.

However, the proposed benchmark introduces all of the following simultaneously.

1. An artificial absolute-grade variable.
2. An artificial 32-bin shape score.
3. An unrelated specimen designated as a reference.
4. A signed difference between those unrelated measurements.
5. A four-terminal outage architecture.
6. A restriction on retained description capacity that ordinary software can bypass.

The empirical relation between reference and object is generated by the investigator. Independent random pairing largely reinstates the independence structure driving the theorem.

Only the within-bean dependence between \(U\) and \(V\) is naturally tested.

There are also just 800 fitting observations for 512 joint cells. Quantile estimation and assignment optimization could heavily influence the measured gain.

For nonuniform sources, cumulative-mass bounds remain useful. The missing-reference term requires separate treatment whenever the reference distribution is nonuniform or correlated with the object.

**My judgment:** a Dry Bean calculation would be worthwhile as a numerical robustness appendix. It cannot provide the decisive real-world semantic-complementarity verdict required for advancement.

A future proposal with genuine matched object-reference measurements and a physically motivated immutable upstream description limit would merit immediate re-review.

---

## Blind-6 — Abalone and Bayesian experimental design

**Decision — KILL, 18/40.**

### A. Channel and reconstruction tables verified

The wire uses 16 data bits and one profile bit.

I checked the permitted systematic repetition and four-symbol extended-code recoveries over all sixteen source words. Individual symbol reliability is exactly \(1/4\) in each profile, with four expected delivered data bits.

The complete reconstruction cardinalities are

| Measurement | Neither | X only | Y only | Both |
|---|---:|---:|---:|---:|
| \(C\) | 64 | 128 | 128 | 256 |
| \(D\) | 31 | 256 | 256 | 256 |
| \(E\) | 64 | 256 | 256 | 256 |

Dividing each entry by 256 gives exact MAP success under the uniform witness.

The crossover is correctly derived.

\[
A_C(t)-A_D(t)=\frac{33-289t}{512},
\]

\[
\boxed{t^\star=\frac{33}{289}}.
\]

### B. Accuracy and entropy verified

| Measurement | Joint outage | Partial outage | Fixed expected accuracy |
|---|---:|---:|---:|
| \(C\) | .625000 | .583333 | .608333 |
| \(D\) | .560547 | .707031 | .619141 |
| \(E\) | .625000 | .750000 | .675000 |

The permitted adaptive design gives

\[
A_P=\frac{421}{640}=.6578125.
\]

Its advantage over fixed \(D\) is

\[
\boxed{\frac{99}{2560}=3.8671875\text{ pp}}.
\]

The no-report posterior entropy under signed difference is

\[
3.284060432731\ \text{bits}.
\]

Hence

| Profile | \(H_C\) | \(H_D\) |
|---|---:|---:|
| Joint | 1 | 1.642030216 |
| Partial | 1 | 1.094686811 |

Entropy minimization indeed selects \(C\) in both specified profiles. The strict entropy inequality is profile-specific and does not hold for every possible \(t\).

### C. Intervention and statistical verification

The no-report lexicographically tie-broken winning sets intersect in exactly fifteen source states.

\[
\Delta_{\mathrm{swap}}=\frac{677}{7680}
=8.8151042\text{ pp}.
\]

The paired probabilities are

\[
p=.3,\quad w=\frac{147}{2560},\quad
l=\frac3{160},\quad d=\frac{39}{512}.
\]

| Power calculation, \(N=1,800\) | Result |
|---|---:|
| Design \(\delta=.025,\alpha=.05\) | 96.8100% |
| Witness effect | 99.9982% |
| Design \(\delta=.025,\alpha=.05/3\) | 92.1204% |

The 2,048 basic reconstruction-table evaluations are correctly counted.

### D. The author's counterexample is fatal

The unrestricted six-bit measurement

\[
E(X,Y)=((X-Y)\bmod16,\lfloor X/4\rfloor)
\]

has exactly 64 outputs.

It achieves the maximum possible no-report accuracy and perfect recovery whenever either remote attribute arrives.

\[
A_E=\frac{27}{40}=67.5\%.
\]

It beats the proposed adaptive experiment by

\[
\frac{11}{640}=1.71875\text{ pp}.
\]

This is a strict dominance result under an unrestricted six-bit local measurement contract.

The proposed [UCI Abalone dataset](https://archive.ics.uci.edu/dataset/1/abalone) contains measurements and ring counts from individual specimens. It offers no physical mechanism making \(C\) and \(D\) mutually exclusive while preventing \(E\).

The experimenter would calculate both grades centrally, then simulate the restriction that generates the theorem.

### E. Prior-art collision

The cited [MD-BED preprint, arXiv:2611.37272v1](https://arxiv.org/abs/2611.37272v1), addresses coordinated decentralized experiment selection. Its setting is related, although it does not establish that this precise finite witness was previously published.

More directly, [Action-BED](https://arxiv.org/abs/2606.23662) explicitly formulates experimental design around expected downstream loss. [MA-BED](https://arxiv.org/abs/2612.11654) extends loss-driven design across intermediate actions and costs.

Selecting the measurement with the greatest expected exact-reconstruction utility is therefore an established design principle. The finite counterexample to entropy optimization is pedagogically useful, with limited independent mechanism novelty.

**Disposition.** Kill. The proposed pilot simulates its decisive physical premise.

---

## Blind-7 — MSNBC and deliberate feedback collisions

**Decision — ADVANCE, 32/40.**

### A. Communication contract verified

| Stage | Charged bits |
|---|---:|
| Reliable sender-selected profile | 1 |
| Reverse feedback, erased with probability \(1/2\) | 1 |
| Reliable final payload | 3 |
| **Total** | **5** |

The sender observes the erasure. The decoder receives no erasure indicator.

The witness contains

\[
\binom82 8^2=1,792
\]

source configurations and 7,168 equiprobable source-query-channel cases.

The decoder always receives exactly four reliable forward bits.

### B. Exact upper bounds verified

For any fixed key pair, a one-way five-bit decoder has at most 32 reconstructed value pairs.

At most 32 of 64 source pairs can receive both answers correctly. Every other source can recover at most one.

\[
A_{\mathrm{oneway}}\le
\frac12+\frac{32}{128}=\frac34.
\]

I additionally constructed a **single global 32-codeword decoder** attaining this bound simultaneously for every key pair using four affine slopes over the eight-element finite field.

Its total correct answers are 2,688 out of 3,584 source-query cases.

Thus the generous one-way ceiling is attainable even without disclosing both keys to the receiver.

For two feedback functions, each key receives a two-bit signature. Independent complementation of the two feedback functions lets the first key’s signature be fixed to zero.

There remain exactly

\[
4^7=16,384
\]

assignments.

For the pair classes \(C,U,D\), the unrestricted conditional ceilings at erasure probability \(1/2\) are \(20/32,26/32,26/32\).

Collision avoidance reduces the \(U\)-class ceiling to \(25/32\).

Consequently,

\[
A_{\mathrm{avoid}}\le
\frac{20C+25U+26D}{28\cdot32}.
\]

My exhaustive enumeration found 27 distinct class-count triples and 630 normalized assignments attaining the optimum.

\[
\boxed{(C,U,D)=(4,16,8)}.
\]

| Competitor | Exact optimum or attained bound |
|---|---:|
| Receiver only | \(1/8=12.5000\%\) |
| Fixed reusable feedback partition | \(41/56=73.2143\%\) |
| Five reliable forward bits | \(3/4=75.0000\%\) |
| Optimized collision avoidance | \(43/56=76.7857\%\) |
| Unrestricted interactive protocol | \(11/14=78.5714\%\) |

The proposed XOR protocol attains the unrestricted interactive bound.

\[
\boxed{
A_P-A_{\mathrm{avoid}}
=\frac1{56}
=1.7857143\text{ pp}.
}
\]

The necessity result is sharp within the specified three-stage channel.

### C. Intervention verified independently

| Quantity | Enumeration |
|---|---:|
| Source configurations | 1,792 |
| Selected profiles changed | 128 |
| Full evaluation cases | 7,168 |
| Proposed successes | 5,632 |
| Forced-avoidance successes | 5,504 |
| Receiver decisions changed | 128 |
| Proposed-only successes | 128 |
| Avoidance-only successes | 0 |
| Actionable erasure cases | 2,048 |
| Baseline errors on actionable cases | 896 |

Thus

\[
p=\frac27,\qquad
e_{\mathrm{baseline}\mid\mathrm{action}}=\frac7{16},
\]

\[
\Delta_{\mathrm{conditional}}=\frac1{16}.
\]

The gain arises exclusively when the profile communicates a jointly useful value relationship and the reverse feedback is erased.

At zero erasure probability, unrestricted and avoidance ceilings both become \(53/56\). The deliberate-collision advantage disappears.

### D. Statistical verification

The largest discordance compatible with the two analytical correctness rates is

\[
2-\frac{11}{14}-\frac{43}{56}=\frac{25}{56}.
\]

| Discordance | Exact power, \(N=12,000,\delta=1/56\) |
|---:|---:|
| \(1/56\) | \(>99.9999\%\) |
| .40 | 86.8548% |
| \(25/56\) | 83.0129% |

All three dossier calculations reproduce.

The stated 88.1-million evaluation estimate also reproduces for the particular accounting convention

\[
64\cdot8\cdot1792\cdot2\cdot3\cdot8\cdot2
=88,080,384.
\]

It is not a full runtime measurement or a complete accounting of unrestricted decoder optimization.

### E. Hostile real-distribution analysis

**The theorem is highly distribution-sensitive.**

For each key pair \(i,j\), let \(M_k(i,j)\) be the cumulative conditional probability of its \(k\) most frequent ordered value pairs.

The following upper bounds apply to arbitrary skewed distributions.

For five reliable forward bits,

\[
A_{5,ij}\le\frac12+\frac12M_{32}(i,j).
\]

For collision avoidance with reverse erasure probability \(1/2\),

\[
A_{ij}\le
\begin{cases}
\frac12+\frac12M_{16},&C,\\[2mm]
\frac34+\frac14M_8,&U,\\[2mm]
\frac34+\frac14M_{16},&D.
\end{cases}
\]

The unrestricted interactive ceiling replaces \(M_8\) with \(M_{16}\) in the \(U\) case.

These bounds clarify when skew can help or destroy the effect.

#### Independently verified skew example that amplifies the phenomenon

For each key pair, assign total probability \(p\) uniformly to the sixteen configurations satisfying

\[
a=b\quad\text{or}\quad a\oplus b=i\oplus j.
\]

Distribute the remaining mass uniformly over the other 48 configurations.

At \(p=1/2\), exhaustive feedback-partition optimization gives

| Method | Accuracy or ceiling |
|---|---:|
| Proposed joint-recovery protocol | \(6/7=85.7143\%\) |
| Optimized avoidance | \(23/28=82.1429\%\) |
| Five-bit one-way ceiling | \(5/6=83.3333\%\) |

The avoidance residual becomes

\[
\boxed{1/28=3.5714\text{ pp}},
\]

twice the original advantage.

#### Skew example that destroys the phenomenon

If both requested values are almost always one predictable editorial group, the receiver-only mode becomes competitive. In the deterministic limit it is perfect.

If all values occupy a codebook of at most 32 globally reconstructible pairs, a five-bit one-way code can likewise recover both answers perfectly.

The analytical separation can therefore amplify, survive, shrink, or vanish. Uniform-source power calculations cannot resolve which outcome applies to MSNBC.

### F. Is MSNBC a legitimate testbed?

**Yes, narrowly, for sparse history retrieval.**

The [official UCI MSNBC release](https://archive.ics.uci.edu/dataset/133/msnbc+com+anonymous+web+data) documents 989,818 user sequences collected over one day, with 17 chronological page categories and a 2.2 MB compressed sequence file under CC BY 4.0.

The proposed key-value relationships correspond to actual outgoing transitions within the same user history.

This is materially stronger than random pairing of unrelated tabular rows. A user-history service can plausibly retain a sparse mapping and answer a downstream query about one category.

The remaining constructed components are the two-key eligibility rule, editorial grouping, uniform private query, and reverse-link erasure channel.

The benchmark measures retrieval from historical logs. It does not establish natural user demand for that exact query or the prevalence of that feedback channel in deployed systems.

Published clickstream analysis reports substantial same-category persistence and heterogeneous initial category frequencies. Those findings make a strong skew-aware one-way competitor especially important. [Dias and Vermunt, Latent class modeling of website users’ search patterns](https://jeroenvermunt.nl/dias2006c.pdf)

#### Important dataset-contract defect

The dossier’s numerical category mapping follows UCI’s descriptive prose.

The [original UCI KDD documentation](https://kdd.ics.uci.edu/databases/msnbc/msnbc.data.html) reproduces a file header whose ordering differs from that prose beginning around the ninth category.

For example, the published header places `msn-news` ninth and `travel` seventeenth.

Blindly hardcoding the submitted numeric mapping would silently change several editorial groups.

The binding preregistration below resolves this by mapping from the actual header names and aborting on any unexpected vocabulary.

### G. Why the lookup objection does not automatically kill this candidate

Every policy here can be implemented as a small table.

Unlike the Rice and Online Shoppers witnesses, the strongest comparison already permits arbitrary decoder tables, arbitrary payload inference, and arbitrary feedback partitions within collision avoidance.

The analytical result identifies a behavior that unrestricted policies must exploit to exceed the avoidance ceiling.

That distinction is scientifically useful. A general table optimizer discovering the same behavior would replicate the structural phenomenon while eliminating a claim that a specialized neural or XOR implementation is necessary.

The relevant broader literature includes [interactive function computation](https://arxiv.org/abs/0801.0756) and [interactive lossy source coding](https://arxiv.org/abs/0908.3512). The dossier’s reported absence of exact keyword matches is insufficient to establish priority.

**Disposition.** Advance the structural empirical question with explicit lethal baselines. Retain a separate kill gate for any implementation-specific novelty claim.

---

## Cross-candidate statistical audit

All submitted paired-power tables reproduce to the stated rounding precision.

For independent binary paired outcomes with discordance \(d\) and net effect \(\delta\), I used

\[
M\sim\operatorname{Bin}(N,d),
\qquad
K\mid M=m\sim
\operatorname{Bin}\left(m,\frac12+\frac{\delta}{2d}\right).
\]

For each \(m\), I computed the largest integer lower rejection cutoff satisfying

\[
2\sum_{j=0}^{k_m}\binom mj
\le\alpha 2^m.
\]

The complementary upper rejection cutoff follows by symmetry. Both tails were included.

The numerical alternative probabilities were evaluated through stable binomial mass recurrences.

The extra unnamed proposal appearing in the shared Blind-5/6 statistical appendix also reproduces its stated \(1/120\) residual, \(157/1000\) actionable mass, and powers of 94.1171%, 98.7503%, and 87.0923%. It is outside the seven-candidate ranking.

Two universal warnings apply.

1. A large knockout effect provides no lower bound on improvement over an independently optimized competitor.
2. Power against zero at a specified alternative does not establish 80% probability of simultaneously achieving a minimum observed effect threshold. The latter conjunction has its own operating characteristics.

---

# 3. Binding Section-3 Pre-Registration

## R42-REV / Blind-7 — Deliberate feedback collisions in sparse history retrieval

**Status — APPROVED FOR PREREGISTRATION ONLY**

**Version — R42-REV-B7-v1**

This complete section must be committed locally, together with the implementation specifications and frozen random seeds, before downloading or inspecting the sequence data.

The present review is read-only. No commit has been made.

### G01 — Scientific hypothesis and scope

The primary hypothesis is that, under a fixed five-bit interactive communication schedule, source-value-dependent selection of a colliding feedback profile improves exact retrieval on real sparse user histories.

The two required forms of evidence are:

1. Held-out superiority over independently optimized collision-avoidance and reliable one-way alternatives.
2. A positive causal contribution from deliberate collisions under the frozen-policy intervention.

The null mechanisms include value skew, common-destination prediction, ordinary task-aware vector quantization, receiver-side lookup, and improved feedback partitioning without deliberate collision selection.

The empirical study evaluates the structural communication mechanism. A separate implementation-specific claim requires superiority over the unrestricted lookup optimizer.

No classification, future-click prediction, natural-language interpretation, or neural generalization claim is authorized.

### G02 — Dataset, licensing, eligibility, and deduplication

**Official release**

- [UCI MSNBC.com Anonymous Web Data, dataset 133](https://archive.ics.uci.edu/dataset/133/msnbc+com+anonymous+web+data)
- DOI [10.24432/C5390X](https://doi.org/10.24432/C5390X)
- Original publisher’s [compressed sequence file](https://kdd.ics.uci.edu/databases/msnbc/msnbc990928.seq.gz)
- David Heckerman, 1999.
- License [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Expected 989,818 user sequences.
- Expected compressed size approximately 2.2 MB.

Use the official sequence archive once. Record its checksum and retrieval timestamp. Attribute the source and disclose the editorial regrouping and transition extraction in every published derivative.

The compressed file must contain a category header and a sequence section.

Validate exactly the 17 expected category names. Parse their actual order. Abort if category names are missing, duplicated, or unexpected.

Freeze the following grouping by name.

| Key | Editorial group | Source category names | Expected IDs under published file header |
|---:|---|---|---|
| 0 | Landing and summary | frontpage, summary | 1, 15 |
| 1 | General and local news | news, local, msn-news | 2, 4, 9 |
| 2 | Technology and business | tech, business | 3, 12 |
| 3 | Opinion and discussion | opinion, bbs | 5, 16 |
| 4 | On-air and miscellaneous | on-air, misc | 6, 7 |
| 5 | Weather and travel | weather, travel | 8, 17 |
| 6 | Health and living | health, living | 10, 11 |
| 7 | Sports | sports, msn-sports | 14, 13 |

Names govern the mapping. A discrepancy from the expected numerical IDs must be logged and resolved exclusively from the header under the frozen name rule.

For a mapped history \((h_1,\ldots,h_T)\):

1. Retain repeated consecutive categories.
2. Inspect \(h_1,\ldots,h_{T-1}\) in chronological order.
3. Select the first two distinct observed keys.
4. For each selected key \(k\), find the largest \(t<T\) with \(h_t=k\).
5. Associate \(k\) with \(h_{t+1}\).
6. Sort the two selected keys numerically, carrying their values with them.
7. Exclude sequences without two eligible keys.

No removal of self-transitions, rare groups, unusual values, or difficult source configurations is permitted.

The independent observational unit is one original user sequence. Each source row contributes at most one example.

Use the source row index as the immutable observation identifier. Reject duplicate ingestion of the same identifier. Retain identical category sequences belonging to distinct source rows because short identical histories are legitimate observations under this dataset.

Report exact-sequence coincidence rates by split. The archive does not provide independent external identity verification. Conclusions are limited to the repository’s user-sequence unit.

### G03 — Frozen splitting and untouched holdout

Use Python 3.12 with a dedicated `random.Random(420701)` generator to shuffle the integers \(1,\ldots,989818\) before outcome modeling or exploration.

Assign row identifiers in the resulting order.

| Partition | Eligible units required |
|---|---:|
| Training | 24,000 |
| Validation | 12,000 |
| Test | 12,000 |

Use the first half of the shuffled identifier universe exclusively for training, the next quarter exclusively for validation, and the final quarter exclusively for testing. Within each region select the first required number of eligible examples in shuffled order.

Any unused observations remain unused.

A separate deterministic data-loader stage may identify eligibility and construct sealed partition files. It may disclose training and validation counts and the binary fact of test sufficiency.

Until the analysis lock:

- No test source-frequency table.
- No test key or value histogram.
- No test query or channel draws exposed to fitting code.
- No test-based optimization, model choice, smoothing selection, threshold choice, or stopping decision.

All preprocessing is fixed by G02. No data-fitted grouping is permitted.

Draw the primary query index and erasure event independently for each test row using a dedicated `random.Random(420702)` stream, consuming two `getrandbits(1)` draws per eligible test record in its frozen order.

The first draw selects the queried key. The second indicates reverse erasure.

Every method receives the identical paired realization for that row.

Training and validation optimization may integrate exactly over both queries and both channel outcomes. This creates no additional independent units.

### G04 — Exact communication contract

The sender observes

\[
X=((i,a),(j,b)),\qquad i<j,
\]

where all four symbols belong to \(\{0,\ldots,7\}\).

The receiver privately knows only \(q\in\{i,j\}\), with uniform query probability.

Communication proceeds under this fixed schedule.

| Stage | Sender | Receiver | Channel | Bits |
|---|---|---|---|---:|
| 1 | Source terminal | Query terminal | Reliable | 1 |
| 2 | Query terminal | Source terminal | Independent erasure, \(e=.5\) | 1 |
| 3 | Source terminal | Query terminal | Reliable | 3 |
| **Total** | | | | **5** |

Stage 1 produces \(s\in\{0,1\}\).

Stage 2 transmits \(g_s(q)\in\{0,1\}\).

Stage 3 produces \(m\in\{0,\ldots,7\}\), conditional on \(X,s\) and the received feedback bit or erasure indication.

The receiver produces

\[
\hat v=d_s(q,m).
\]

The receiver never observes the erasure outcome.

Prohibited information includes source-row identifiers, other session features, active-key-pair disclosure, test dictionaries, variable lengths, timing modulation, source-dependent scheduling, free indices, additional acknowledgements, and retransmission.

All codebooks and decoder functions are fixed before evaluation.

The five-reliable-forward-bit competitor is expressly authorized as an intentionally generous alternative channel allocation.

### G05 — Proposed family and unrestricted optimization

#### G05.1 — Fixed analytical protocol

Run the original XOR construction without fitting.

\[
g_s(q)=\operatorname{bit}_s(q),\qquad
d_s(q,m)=m\oplus sq.
\]

Choose a jointly recoverable profile first, then a separating profile, then profile zero. Resolve ties using the smallest profile.

For erased or uninformative feedback, use the smaller key as canonical unless joint recovery is possible.

This protocol is a frozen reference.

#### G05.2 — Empirically optimized collision-aware policy \(P\)

Fit unrestricted feedback functions and per-profile, per-key permutation decoder rows.

For each \(s,q\), the eight decoder entries must form a permutation of the eight possible values.

For each source configuration and profile, compute whether the two correct values share an available payload.

Prefer jointly recoverable profiles. Among equal-utility profiles, prefer separation and then the smallest profile index.

Use the optimal payload for each feedback outcome. Resolve equal payload utilities by smallest integer payload.

#### G05.3 — Unrestricted empirical table optimizer \(T\)

Fit arbitrary deterministic decoder arrays

\[
d_s(q,m)\in\{0,\ldots,7\},
\]

including nonpermutations and repeated reconstructed values.

For any fixed decoder, define the correct-answer support

\[
B_s(q,v)=\{m:d_s(q,m)=v\}.
\]

For each source \(X\), calculate

\[
h_s=\max_m\big[
\mathbf1\{m\in B_s(i,a)\}+
\mathbf1\{m\in B_s(j,b)\}
\big].
\]

If the feedback separates the keys, its successful-arrival score is

\[
r_s=\mathbf1[B_s(i,a)\ne\varnothing]
+\mathbf1[B_s(j,b)\ne\varnothing].
\]

Otherwise set \(r_s=h_s\).

The profile’s expected exact-match utility is

\[
u_s(X)=\frac{h_s+r_s}{4}.
\]

This is an exact best response for the specified decoder and feedback functions.

Select the maximizing admissible profile separately on every source configuration. Ties prefer separation and then the smaller profile index.

#### G05.4 — Frozen fitting procedure

Use aggregated training counts over the 1,792 possible source configurations.

Use 16 initializations and six complete alternating sweeps for each optimized policy family.

Initialization zero is the analytical XOR decoder. Initialization one uses identity rows. Remaining initializations use shuffled permutation rows from dedicated generators with seeds \(420800+r\), where \(r\) is the initialization number.

For arbitrary-table families, include both randomly generated unrestricted rows and permutation initializations, alternating by initialization parity after the two fixed starts.

Each sweep performs the following operations.

1. Compute exact source-specific payload best responses for each candidate profile.
2. Enumerate all 16,384 complement-normalized feedback assignments using cached key-pair score contributions.
3. Select the maximum training objective, with lexicographic tie-breaking.
4. Recompute the encoder best response.
5. Update every decoder row by exact weighted conditional majority for unrestricted tables, or by maximum-weight one-to-one assignment for permutation rows.
6. Retain the highest-scoring training iterate, including initialization.

Resolve all decoder-assignment ties lexicographically.

Retain one training winner per family. No tuning from test data or additional random restarts is allowed.

The search is exhaustive over feedback partitions conditional on the current decoder. Alternating joint optimization is heuristic. No global empirical optimality claim is permitted.

### G06 — Mandatory lethal comparators

All comparators must be completed before test release.

| ID | Comparator | Binding implementation |
|---|---|---|
| B0 | Receiver-only | Training conditional mode of value given queried key |
| B1 | Direct-value transmission | Canonical-key payload and optimized feedback-based selection, including most-likely other-value decoding |
| B2 | Fixed feedback | One feedback partition used for both headers, with unrestricted value-dependent header and payload optimization |
| B3 | Optimized collision avoidance | Same unrestricted table optimizer as \(T\), forcing separation whenever either profile permits it |
| B4 | Conventional fixed XOR avoidance | Analytical decoder and feedback functions, forcing separation whenever possible |
| B5 | Four-bit forward task-aware VQ | Sixteen arbitrary key-to-value reconstruction rows, optimized under uniform private-query loss |
| B6 | Five-bit forward task-aware VQ | Thirty-two arbitrary reconstruction rows optimized on empirical source frequencies |
| B7 | Unrestricted interactive table | The complete \(T\) optimizer of G05.3 |
| B8 | Receiver-side empirical lookup | Conditional MAP from the actual observed decoder transcript of each frozen protocol |
| B9 | Flexible supervised receiver | Regularized tree-ensemble decoder trained on the available transcript |

For B5 and B6, an individual reconstruction row specifies one predicted value for each of eight possible queried keys.

Fit using the same 16 initializations and six assignment/update sweeps.

The assignment step selects the row maximizing exact-query expected accuracy. The update step chooses each row/key’s weighted modal value. Include a constant-value initialization and an affine-code initialization. Use seeds \(421000+r\) for the remaining starts.

A fixed-length 32-symbol task-aware code subsumes any single-episode prefix code that uses at most five forward bits. A variable-length Huffman code with occasional transmissions exceeding five bits is inadmissible.

B8 uses add-one smoothing within the exact transcript state and falls back to the key-conditioned training mode for unseen states.

B9 uses `GradientBoostingClassifier` with 40 estimators, maximum depth 3, learning rate 0.1, and random state 42. Its input consists exclusively of the received header, payload and private key, encoded as binary features. For one-way protocols it receives the corresponding forward bits and private key. Aggregate training examples with identical features and targets using sample weights.

The receiver gets no feedback-erasure indicator.

For each nonmechanism protocol, choose its best receiver variant on validation accuracy. Freeze the strongest nonmechanism comparator by validation accuracy, ties resolved by increasing comparator ID.

Report every individual comparator separately.

Also compute the \(M_8,M_{16},M_{32}\) skew-aware ceilings from G02 training and validation distributions. They are analytical diagnostics. They must not be misrepresented as attainable globally optimized empirical accuracies.

### G07 — Outcomes, intervention, statistical tests, and gates

#### Primary outcome

For each independent test user,

\[
Y_i^A=\mathbf1[\hat v_i^A=v_i(q_i)].
\]

The primary estimated effect against comparator \(B\) is

\[
\hat\Delta_{A,B}=
\frac1N\sum_{i=1}^N(Y_i^A-Y_i^B).
\]

The minimum worthwhile improvement is frozen at

\[
\boxed{\delta_{\min}=1/56}.
\]

At \(N=12,000\), this requires at least **215 net paired wins**.

#### Exact paired test

For each required comparison, let

\[
W=\sum_i\mathbf1[Y_i^A=1,Y_i^B=0],
\]

\[
L=\sum_i\mathbf1[Y_i^A=0,Y_i^B=1].
\]

The two-sided exact paired-binomial value is

\[
p_{\mathrm{exact}}=
\min\left(
1,\,
2\sum_{k=0}^{\min(W,L)}
\binom{W+L}{k}2^{-(W+L)}
\right).
\]

Set \(p=1\) when \(W+L=0\).

Significance requires strictly \(p_{\mathrm{exact}}<.05\), with positive net gain.

The binding success rule is a conjunction of prespecified superiority and intervention comparisons. No choice among favorable test-set comparisons is permitted.

#### Mechanism intervention

For a frozen policy \(A\), construct \(A^{-}\) using the identical decoder, feedback functions, payload alphabet, and physical channel.

On configurations where exactly one profile separates the keys, force that separating profile.

Recompute only the best payload conditional on that forced selection. Leave every other action unchanged.

Record:

- Profile changes.
- Final decision changes.
- Paired wins and losses.
- Erasure-conditioned effects.
- Successful-feedback effects.
- Presence of joint recovery under the selected colliding profile.
- Cases in which the separating profile also permits joint recovery.

A deliberate joint-recovery event requires selection of a colliding profile while a separating alternative exists, joint recovery is available under the selected profile, and joint recovery is unavailable under the separating alternative.

The mechanism attribution must distinguish these events from simple selection of a profile with a better marginal decoder.

#### Binding PASS/KILL gates

**P1 — Data integrity**

PASS requires the official archive, valid header, valid row identifiers, correct mapping and all three minimum eligible split counts.

Otherwise KILL.

**P2 — Nondegenerate retrieval**

PASS requires at least two distinct observed destination values for each retained key in training and observed nonzero source mass on configurations where exactly one profile separates the keys under the fitted policy.

Otherwise KILL.

**P3 — Validation headroom**

For the proposed policy, calculate the fraction \(p_a\) of validation episodes in the erasure-plus-one-separating-profile stratum, integrating over the frozen channel law.

Let \(e_a\) denote the forced-avoidance conditional error there.

Require

\[
p_ae_a\ge1/56.
\]

Also require conditional discordance estimates compatible with at least 80% exact paired-test power at the design effect and \(N=12,000\) against optimized avoidance and five-bit forward coding.

Failure of either condition is KILL before opening the holdout.

**P4 — Competitive superiority**

On the untouched holdout, both \(P\) and \(T\) must exceed each of the following by at least \(1/56\), with strictly significant two-sided paired tests.

- Validation-selected strongest nonmechanism comparator.
- B3 optimized collision avoidance.
- B6 five-bit task-aware VQ, including its selected receiver.

Duplicated comparisons are evaluated once.

Any failure is KILL.

**P5 — Structural necessity**

Both \(P\) and \(T\) must outperform their own frozen forced-separation interventions with positive net paired wins and \(p_{\mathrm{exact}}<.05\).

If an unrestricted empirical table reaches equivalent or greater utility without a significant collision-selection contribution, KILL the mechanism claim.

**P6 — Mechanism localization**

For \(P\), every positive intervention win must occur on a feedback erasure involving deliberate joint recovery as defined above.

Successful-feedback intervention losses must be zero.

For \(T\), the net gain specifically attributable to deliberate joint-recovery events must be positive and separately significant. An unrestricted optimizer benefiting exclusively from marginal decoder asymmetries fails this gate.

Otherwise KILL.

**P7 — Reliable-feedback negative control**

Re-evaluate the frozen policies on the same test sources with feedback always delivered. Use this as a diagnostic, without adding independent observations to the main test.

For \(P\), forced separation must eliminate the joint-recovery gain exactly.

A positive residual from another mechanism requires KILL of the claimed attribution.

**P8 — Implementation novelty**

Compare \(P\) against \(T\) and receiver variants using the same held-out observations.

A tie, loss, or nonsignificant positive difference against unrestricted lookup kills any specialized-encoder superiority claim.

If P1–P7 pass and the unrestricted optimizer independently relies on deliberate joint recovery, retain only the structural scientific result.

No neural research expansion is authorized on the basis of a lookup tie.

**P9 — Reproducibility**

Require complete frozen-policy tables, recorded random seeds, all baseline outputs, all paired counts, intervention counts, and the full computation accounting.

Missing mandatory comparisons or post-holdout tuning means KILL.

### G08 — Hard resource cap and reporting

| Resource | Binding ceiling |
|---|---:|
| GPU | **0 GPU-minutes** |
| Aggregate CPU time | **600 CPU-seconds** |
| CPU execution | Single process, single computational thread |
| Peak resident memory | 2 GiB |
| Compressed dataset | Under 100 MB |
| Training observations | 24,000 |
| Validation observations | 12,000 |
| Independent primary test observations | 12,000 |
| Optimizer starts | 16 per family |
| Alternating sweeps | 6 per start |
| Holdout releases | 1 |

Use compiled or vectorized aggregation over the 1,792 source states. Cache the pairwise contributions of each feedback-signature relation.

The CPU budget includes ingestion, fitting, validation, lethal comparator optimization, inference, interventions, testing and reporting.

A timeout before completing the required competitors constitutes **KILL under the authorized budget**. It cannot justify reporting a favorable result against a weaker unfinished baseline set.

The final empirical report must include the following.

1. Eligibility and exclusion counts.
2. Empirical key-pair and destination concentration.
3. Training and validation skew ceilings.
4. Complete held-out accuracy and paired-discordance tables.
5. Intervention counts by channel outcome and joint-recovery status.
6. Reliable-feedback negative-control results.
7. Actual CPU time and peak memory.
8. Individual P1–P9 verdicts and the resulting disposition.

---

## Final authorization

| Candidate | Authorized next action |
|---|---|
| Blind-1 | Repair mathematical certificate and reassess physical target |
| Blind-2 | None under submitted proposal |
| Blind-3 | None |
| Blind-4 | None |
| Blind-5 | Preserve sharp theorem and seek a genuine paired-observation setting |
| Blind-6 | None |
| **Blind-7** | **Commit the binding preregistration, then perform the capped CPU-only pilot** |

**Round 42 result: 1 ADVANCE, 2 DEFER, 4 KILL.**

Blind-7 earns advancement because its sharp communication theorem survives unrestricted decoder and feedback-partition analysis, its source relationships arise within real recorded histories, and an inexpensive negative result against skew-aware coding would resolve a meaningful scientific uncertainty.

No empirical superiority has been assumed.