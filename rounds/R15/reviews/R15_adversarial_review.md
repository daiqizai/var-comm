# R15-REV — Independent Hostile Blind Review

**Cycle 4 · Round 3 · Overturning Common Intuitions on Real Systems**

## 1. Executive verdict

**ADVANCE 1 · DEFER 3 · KILL 3**

Only **Blind-6** earns a Phase-4 screening allocation. Its central question survives algebraic inspection, its strongest competing explanations can be tested cheaply, and its proposed intervention can isolate the value of causal history.

Blind-4 contains an especially dangerous decoder ambiguity. Blind-2 suffers an exact scheduling equivalence. Blind-7 presents a classical index-assignment problem with a small unconditional exposure.

| Candidate | Novelty /10 | Mechanism /10 | Baselines /10 | Feasibility /10 | Score /40 | Verdict | Deadliest killer |
|---|---:|---:|---:|---:|---:|---|---|
| Blind-1 | 7 | 9 | 4 | 6 | **26** | **DEFER** | Contiguous packing and zero-bit refinement shrinkage |
| Blind-2 | 5 | 9 | 1 | 6 | **21** | **KILL** | Exact frozen-multiset scheduling equivalence |
| Blind-3 | 8 | 7 | 4 | 5 | **24** | **DEFER** | Within-cluster posterior sampling and evaluator validity |
| Blind-4 | 8 | 6 | 5 | 8 | **27** | **DEFER** | False unique list matches and modulo-32 increments |
| Blind-5 | 5 | 8 | 2 | 7 | **22** | **KILL** | Combined serve-and-clarify action |
| Blind-6 | 7 | 9 | 6 | 9 | **31** | **ADVANCE** | History-independent expected range-maximum coding |
| Blind-7 | 3 | 8 | 1 | 6 | **18** | **KILL** | XOR with independent index relabeling |

**Evidence boundary.** I read only the supplied dossier. All calculations below are analytical or synthetic checks, including short read-only, in-memory Python calculations. No experimental outcomes are claimed. No datasets, confirmation holdouts, repository metadata, or external literature were accessed. Consequently, the dossier's literature descriptions are treated as supplied claims, without independent bibliographic verification.

---

## 2. Deep hostile audit

### Blind-1 — Partial depth refinements

**26/40 · DEFER**

The identity is correct. The interpretation needs substantial tightening.

#### Analytical verification

For different packet groups,

\[
\Pr(M_i=M_j=1)=\frac{m(m-1)}{56}.
\]

Expanding the quadratic loss gives exactly

\[
\mathbb E[R_m]
=R_0-\frac m8A+\frac{m(8-m)}{56}C.
\]

The three stated reversal thresholds follow.

However,

\[
\mathbb E[R_{m+1}-R_m]
=-\frac A8+\frac{7-2m}{56}C.
\]

For \(A>0,C>0\), this is **strictly negative throughout \(m=5,6,7\)**.

Thus the proposed positive-interaction mechanism predicts that accepting partial refinements can be worse than rejecting them altogether, while receiving additional packets within the recoverable regime improves expected slope error.

That distinction materially narrows the headline.

#### Unconditional exposure

**Analytical check**, assuming illustrative independent packet erasure \(p=0.25\), which the candidate has not preregistered.

\[
\Pr(5\le m\le7)=0.786072.
\]

This candidate has substantial exposure. The small-probability objection is relatively weak.

If coarse-loss outcomes are identical between methods,

\[
\mathbb E[R_{\rm partial}-R_{\rm ignore}]
=-0.697083A+0.155731C.
\]

An unconditional reversal therefore requires

\[
\boxed{C>4.47619A}.
\]

Passing the \(m=5\) conditional threshold is insufficient.

#### Deadliest classical bypass

A \(32\times32\) tile has 1,984 undirected four-neighbor edges. Eight contiguous \(8\times16\) regions cut only 128 edges, approximately **6.45%**.

This does not bound weighted interaction energy by 6.45%, but it makes dispersed interleaving an extremely vulnerable comparator.

An even cheaper intervention is reconstruction shrinkage,

\[
\widehat d_i=b_i+\alpha M_i u_i,\qquad 0\le\alpha\le1.
\]

Let \(U=\sum_Ew_{ij}(u_i-u_j)^2\). Then

\[
\left.\frac{d}{d\alpha}\mathbb E[R_m(\alpha)]
\right|_{\alpha=0}
=-\frac m8(A+U).
\]

Whenever \(A>0\), some positive shrinkage improves expected slope error over rejecting everything. Every scaled refinement still satisfies the original pointwise non-worsening condition.

This is a zero-wire classical repair.

#### Remaining defects

- The exact result concerns disparity gradients. Calibrated normal angles involve nonlinear geometry, invalid pixels, occlusion boundaries and normalization.
- A scene-level study with eight independent scenes has limited power. Additional public scenes require a frozen eligibility rule.
- A mapping constructed from coarse geometry must be reconstructible identically at both endpoints.
- The meaningful comparison is against contiguous packing with optimized shrinkage, interpolation and equivalent-rate protection.

**Re-entry condition:** Demonstrate an unconditional calibrated-normal reversal under a defensible packetization and establish that the proposed remedy beats contiguous packing with optimized shrinkage. Freeze the independent scene list before screening.

---

### Blind-2 — Correlated evidence retrieval

**21/40 · KILL**

The probability calculation is correct. The central retrieval-selection claim collapses under permutation symmetry.

#### Exact scheduling equivalence

Let \(a=(a_1,\ldots,a_4)\) be an allocation and \(W_X(d,e)\) the conditional probability that documents \(d,e\) constitute the required evidence.

The policy objective is

\[
V_M(a)=\sum_{\{i,j\}}P_M(\{i,j\})W_X(a_i,a_j).
\]

For every history pair \(M\), there exists an endpoint permutation \(\pi_M\) taking a fixed reference pair \(M_0\) to \(M\). The proposed channel satisfies

\[
P_M(S)=P_{M_0}(\pi_M^{-1}S).
\]

Consequently,

\[
V_M(\pi_M a)=V_{M_0}(a).
\]

Choose any maximizing allocation \(a^*\) for \(M_0\). Then

\[
\boxed{a^*(X,M)=\pi_M a^*(X,M_0)}
\]

is optimal for every history.

**The optimal document multiset can be frozen exactly.** This holds for arbitrary document-pair posteriors under the stated exchangeable utility and fixed-\(\rho\) contract. Exhaustive neural allocation search cannot escape this equivalence.

#### Numerical verification

The dossier correctly obtains

\[
V_{\rm blind}^{\rm oracle}=\frac23,\qquad
V_{\rm aware}^{\rm oracle}=\frac{2+\rho}{3}.
\]

At \(\rho=0.9,r=0.8\), the gain is \(0.106667\). The exact two-percentage-point threshold is \(r=0.710345\), approximately as stated.

The entire gold-pair gain is obtainable by rearranging two copies of each document.

#### Architectural and data defects

- If workers can jointly construct coded responses, an appropriate two-of-four MDS response architecture can eliminate this particular scheduling advantage. The single-document execution restriction needs physical justification.
- Independently replicated workers do not imply independent deadline events. Exactly two successes creates strong dependence by construction.
- A bandwidth trace alone cannot certify the required four-endpoint conditional completion law.
- Gold supporting documents, candidate documents and question features must have clearly separated availability.

**Verdict:** The residual result is a legitimate correlation-aware scheduling example. The claimed history-dependent AI evidence-selection mechanism is algebraically unnecessary. Kill the current proposal.

---

### Blind-3 — The poisoned VAR scale

**24/40 · DEFER**

The strongest prospective neural story in the dossier. It is also exceptionally vulnerable to decoder mismatch and evaluator artifacts.

#### The decomposition proves very little by itself

Define

\[
H_{\rm condition}=L_{\rm native}-L_{\rm split},
\quad
G_{\rm direct}=L_{\rm base}-L_{\rm split}.
\]

Then

\[
L_{\rm native}-L_{\rm base}
=H_{\rm condition}-G_{\rm direct}
\]

is an accounting identity. Its scientific content depends entirely on the intervention's validity and the measured signs and magnitudes.

The split decoder must specify the complete autoregressive state, including cached representations and subsequent scale inputs. Matching a nominal latent accumulator does not establish that all other conditioning paths are controlled.

#### Deadliest baseline — restricted posterior sampling

The supplied posterior sampler is mandatory.

For an ideal calibrated predictor under squared factual loss, additional conditioning information has the opposite population implication:

\[
\mathbb E[(Y-\mathbb E[Y\mid Z])^2]
-
\mathbb E[(Y-\mathbb E[Y\mid Z,C])^2]
=
\mathbb E[
(\mathbb E[Y\mid Z,C]-\mathbb E[Y\mid Z])^2
]\ge0.
\]

A reversal remains scientifically possible for the frozen mismatched generator. A successful posterior correction would substantially weaken the claimed generality.

The implementation must specify whether clustering restrictions precede top-\(k\)/top-\(p\) truncation. An empty intersection otherwise produces an undefined posterior or an uncontrolled fallback.

#### Evaluator integrity

The diagonal-free Brier estimator is unbiased for squared error of the conditional sample mean under appropriate independent draws. Four samples do not create four independent images.

Critical missing specifications include:

- Exact factual targets and relation definitions.
- Ground-truth matching of generated objects to annotated instances.
- Handling of missing, duplicated and hallucinated objects.
- Clean-image evaluator sensitivity and false-positive rates.
- Separation between factual correctness, detector confidence and perceptual similarity.

A decoder can improve detector recognizability without improving source fidelity.

The primary comparison also consumes exactly 256 additional source bits. A direct 256-bit semantic side channel is a serious competing use of that budget.

#### Literature exposure

The dossier itself places this candidate near Logit Refiner, IGG, LSRS and SAVAR-style mechanisms. New evidence would need to isolate source-conditioned degradation beyond previously described cross-scale generation errors.

**Re-entry condition:** Freeze the factual evaluator, establish its clean-image reliability, demonstrate a fully specified conditioning intervention, and show that the reversal survives restricted posterior sampling at the primary rate. The stated GPU budget needs a credible accounting across all decoder arms.

---

### Blind-4 — Receiver-state-assisted SQL snapshots

**27/40 · DEFER**

There is a genuine coding idea here. The current list decoder has a potentially fatal correctness defect, and its headline baseline exaggerates the available gain.

#### Analytical verification

At \(p=0.25\),

\[
q_2=\frac{243}{256}=0.94921875,\qquad
q_3=\frac{189}{256}=0.73828125.
\]

The crossover occurs at

\[
\frac{\log q_3}{\log q_2}=5.822212.
\]

At visit six,

\[
q_2^6=0.731472<0.738281=q_3.
\]

The fixed-venue determinant \(st(t-s)\) is nonzero. It proves unique recovery **conditional on the correct venue hypothesis**.

It does not establish unique identification of the venue.

#### Lethal synthetic counterexample — false unique commit

**Synthetic analytical check.** Use the natural 23-bit venue, 20-bit minute and 7-bit count packing implied by the dossier, with four low count bits and three high count bits.

\[
A=v\ll1,\quad
B=(l\ll4)\mathbin{\vert}(n\bmod16),
\]

\[
C=((f\oplus l)\ll4)\mathbin{\vert}
((n\gg4)\ll1).
\]

Two distinct valid rows yield identical received packets for \(s=1,2\).

| Field | Actual row | Wrong stored-venue hypothesis |
|---|---:|---:|
| Venue | 1024 | 1280 |
| First minute | 32 | 0 |
| Last minute | 112 | 64 |
| Count | 2 | 2 |
| \(A\) | `000800` | `000A00` |
| \(B\) | `000702` | `000402` |
| \(C\) | `000500` | `000400` |
| \(Y_1\) | `000A02` | `000A02` |
| \(Y_2\) | `001204` | `001204` |

These byte values require no field-polynomial reduction in this calculation.

Suppose the receiver knows only venue 1280, with first and last minute zero and count one. The first visit to venue 1024 was erased.

The wrong hypothesis passes the stored first-minute check, count progression and chronological consistency, absent an additional exact timestamp side channel. The true venue is absent from the candidate list.

The \(C=0\) alternative gives count two, so it cannot explain a legitimate first visit under this packing.

**The decoder can uniquely commit the wrong row.**

This synthetic construction establishes a possibility, not an empirical error frequency. It invalidates any claim that uniqueness within the receiver's incomplete directory guarantees correctness.

#### Modulo-32 materially changes the phase boundary

With 48 source bits, the incremental code can carry a cumulative count residue.

Assuming the first visit was received, gaps of up to 32 visits between successful receptions can be unwrapped exactly. Under independent erasure, the probability of a run of 32 failed \(RS(4,2)\) updates in 96 calls is bounded by

\[
96(1-q_2)^{32}<3.7\times10^{-40}.
\]

Ignoring that negligible event, correct first and latest updates suffice for exact rows on revisits:

\[
P_{\rm packed}\simeq q_2^2=0.901016.
\]

Even an ideal two-packet snapshot decoder achieving \(q_2\) has only

\[
q_2-q_2^2=0.048203
\]

of available improvement on repeat rows under this comparison.

If first-visit performance is equal, a two-percentage-point aggregate gain requires at least

\[
\frac{0.02}{0.048203}=41.49\%
\]

repeat-row exposure under the actual prefix-weighted metric, even before list ambiguities and other losses.

That exposure is unknown.

#### Additional concerns

- Injected wrong venues contaminate future receiver state and the union-of-keys denominator.
- Archived-state permutation tests isolate one-step decoding behavior but cannot replace closed-loop replay.
- Header fields must be audited for implicit venue order, timestamps and shared counters.
- Causal dictionaries and compressed repeat records deserve equal treatment.

**Re-entry condition:** Repair or explicitly model false unique commits, measure closed-loop corruption, and establish sufficient repeat-row exposure against modulo-32 packing. A proof involving only the two-by-two determinant is inadequate.

---

### Blind-5 — Clarify or serve

**22/40 · KILL**

The threshold calculation is valid under a restrictive action space. The main reversal is exposed to an elementary interface bypass.

#### Analytical verification

For \(A>p_1\),

\[
V_Q-V_D=q(A-p_1)-p_2,
\]

so the stated decision threshold follows.

| Quantity | \(K=4\) | \(K=5\) |
|---|---:|---:|
| Adaptive success at \(A=0.8\) | 0.564688 | 0.488750 |
| Perfect blind oracle at 25% | 0.500000 | 0.400000 |
| Perfect blind oracle at 30% | 0.500000 | 0.440000 |
| Gain against 30% oracle | 6.469 pp | 4.875 pp |
| Minimum \(A\) for +2 pp against 30% | 0.606757 | 0.675676 |

The dossier's \(K=5\) threshold of approximately 0.503 applies to the 25% comparator. It cannot support the stronger 30% headline.

The low-history \(K=5\) decision margin is 0.185. The greater-than-0.23 margin applies to the stated \(K=4\) example.

#### Lethal architectural bypass

Permit a first response containing one result and a short clarification. With perfect interpretation of a timely answer and a distinct fallback result under silence,

\[
V_{\rm hybrid}=q+(1-q)\frac2K.
\]

At \(q=0.30\),

\[
V_{\rm hybrid}=
\begin{cases}
0.65,&K=4,\\
0.58,&K=5.
\end{cases}
\]

Both dominate the projected adaptive assistant.

Indeed, the hybrid needs timely probabilities of only 12.94% and 14.79%, respectively, to match those projections with perfect interpretation.

A progressive answer, spoken prefix or appended clarification can therefore tolerate substantial additional latency.

#### Scope and novelty

The predictive-channel advantage is the standard value of information associated with

\[
\mathbb E[\max(V_D,V_Q(q))]
\ge
\max(V_D,V_Q(\mathbb E[q])).
\]

The selected history distribution makes this effect large by construction. The real-system question is whether those conditional reliability extremes occur at adequate prevalence under measured interactions.

Forty topics provide forty independent units. Replaying 160 masks per topic does not strengthen topic-level generalization proportionally.

The dossier distinguishes Onset through unreliable feedback. That distinction alone does not establish a sufficient scientific advance over standard sequential decision theory.

**Verdict:** Kill under the proposed general assistant framing. An independently justified physically exclusive action interface would constitute a materially different proposal.

---

### Blind-6 — Causal range-maximum session coding

**31/40 · ADVANCE**

The most defensible candidate, subject to an aggressive sufficient-statistic challenge.

#### Verified mathematical mechanism

The integrated threshold identity holds when both maxima lie in \([0,T]\). Otherwise the exact expression uses clipped maxima:

\[
\int_0^T|Q-\widehat Q|\,d\tau
=
|\operatorname{clip}(M,0,T)
-\operatorname{clip}(\widehat M,0,T)|.
\]

Expected disagreement under uniform thresholds divides this quantity by \(T\).

The nearest-larger-neighbor weight is correct when maxima are unique. With ties, one side requires a strict comparison and the other a non-strict comparison to assign each interval exactly once.

#### Stronger pointwise reversal witness

The supplied witness establishes a reversal in aggregate reconstruction error. It does not establish coordinatewise superiority.

**Synthetic analytical check**, using log-gap values:

\[
x=(6,7,6),\quad
y=(6,7.875,6),\quad
z=(7,6,7).
\]

Then

\[
|x-y|=(0,0.875,0)
<
(1,1,1)=|x-z|
\]

coordinatewise.

Across all six intervals,

\[
\sum|M(x)-M(y)|=3.5,\qquad
\sum|M(x)-M(z)|=3.
\]

Thus the stronger intuition can genuinely fail.

There is also a limiting theorem. If both reconstructions preserve the identity of the true maximizer on every interval, coordinatewise improvement guarantees non-increasing range-maximum error. Literal pointwise reversals therefore require a change in maximizer structure or an equivalent tie effect.

#### Why history might matter

Of the 8,256 intervals,

\[
8256-8\binom{17}{2}=7168
\]

cross block boundaries. That is **86.82%** of the workload.

However, cross-block interval count is not cross-block decision sensitivity. An earlier dominant maximum can make every current candidate equivalent for many such intervals.

This distinction should determine the first falsification test.

#### Derived classical sufficient statistic

Let \(a_i,b_i\) be the true and reconstructed previous-block suffix maxima. Let \(u,v\) be the true and candidate-reconstructed current prefix maxima.

Define

\[
S_z(t)=\sum_i\max(z_i,t).
\]

Then the complete cross-block contribution is

\[
\begin{aligned}
&\sum_i|\max(a_i,u)-\max(b_i,v)|\\
&=2S_{a\vee b}(\max(u,v))-S_a(u)-S_b(v).
\end{aligned}
\]

This follows directly from \(|x-y|=2\max(x,y)-x-y\).

Only three suffix-value distributions are required. Sorted values and prefix sums support efficient exact evaluation.

This produces a particularly dangerous comparator. Replace the actual user-specific distributions with position-matched expected distributions estimated from calibration users. The resulting encoder retains the workload geometry while discarding the current user's historical state.

If it matches \(C_0\), the claimed value of causal history collapses.

#### Other lethal baselines

- A monotone scalar quantizer satisfies
  \[
  \max_i Q(x_i)=Q(\max_i x_i).
  \]
  Optimize its levels for the distribution of queried maxima.
- A simple two-half-block coder spends 24 base bits, three maximum-position bits and five refinement bits per eight-gap half. Total cost is exactly 64 bits per block.
- A Cartesian tree over 16 entries has \(35{,}357{,}670\) possible shapes and can encode topology in 26 bits, leaving 38 bits for value information.
- Direct suffix-maximum coding and rank-conditioned refinement compete directly with the proposed pair-selector overhead.

The proposed \(C_0\) is a causal greedy optimizer. It does not minimize future query losses. Early errors can persist across many later queries.

**Why advance:** The remaining scientific question is precise, experimentally falsifiable and inexpensive. A genuine advantage over expected-history coding and direct maximum-oriented representations would constitute a useful result.

---

### Blind-7 — GF(256) parity versus Latin squares

**18/40 · KILL**

The algebra is valid. The GF coefficient contribution is exactly reproducible by independent index relabeling.

#### Exact baseline collapse

Define the permutation

\[
\pi_c(b)=cb,\qquad c\ne0.
\]

Multiplication by a nonzero field element is bijective. Consequently,

\[
A+cB=A\oplus\pi_c(B).
\]

Every proposed GF coefficient is precisely XOR after a fixed permutation of the second index alphabet.

The permutation is invertible at the decoder and requires no per-window metadata. It can be applied internally on the parity path while preserving both transmitted systematic packets.

Thus optimized XOR index assignment contains the entire 255-coefficient GF family.

A general nonlinear Latin square might exceed this family, but that is the remaining multiple-description index-assignment optimization problem flagged by the dossier's own literature.

#### Small-probability trap

At \(p=0.25\),

\[
p^2(1-p)=\frac3{64}=0.046875.
\]

The unconditional improvement is exactly diluted by a factor of

\[
\frac{64}{3}=21.3333.
\]

For an absolute unconditional NMSE improvement of 0.01, the parity-only branch must improve by at least 0.21333 NMSE units.

For 0.02, it must improve by 0.42667.

No universal bound of 0.046875 on NMSE improvement follows without a bound on conditional distortion. The dilution factor itself is exact.

#### Remaining defects

- \(A=B\) proves diagonal collapse. The frequency and distortion-weighted importance of diagonal pairs are unknown.
- A parity-only decoder should exploit the full conditional distribution and temporal context.
- A lower-rate source with stronger protection or repetition affects additional loss branches.
- The wire rate is 3 payload bits/scalar including parity, but **3.1875 bits/scalar including headers**.
- Twenty screening subjects, with repeated records grouped correctly, remain twenty independent units.
- Optimizing a large Latin-square LUT creates substantial calibration-overfitting exposure.

**Verdict:** Kill. The GF comparison is subsumed algebraically. The nonlinear remainder has substantial classical overlap and limited unconditional exposure.

---

## 3. Final Phase-4 execution order

### Sole allocation — Blind-6

**Budget ceiling:** 540 CPU-seconds, zero GPU allocation.

**Single deadliest baseline to execute first:** The position-matched, calibration-expected cross-block range-maximum selector, denoted \(\bar C\).

Use the same 240 candidate streams, same quantizers, same wire budget and same candidate tie-breaking rule as \(C_0\). Estimate the expected suffix-distribution objective using exactly the 32 calibration users. Freeze it before evaluating the 96 screening users.

The difference between \(C_0\) and \(\bar C\) isolates whether individual causal history improves coding decisions beyond ordinary workload-aware quantization.

No neural codec, beam search or additional baseline development should consume the remaining budget if this first comparison fails.

### Frozen evaluation definitions

The following thresholds are reviewer-imposed screening requirements. They are prospective decision criteria.

Fix \(T=32\) log-seconds before screening, with clipping at both endpoints. For user \(u\), define

\[
D_u(c)=
\frac{1}{8256T}
\sum_{i<j}
|\operatorname{clip}(M_{ij})-
\operatorname{clip}(\widehat M_{ij}^{c})|.
\]

Define reconstruction error

\[
E_u(c)=\frac1{128}\sum_t|x_t-\widehat x_t^c|.
\]

For each comparator \(b\), define

\[
\Delta_b=\overline{D(b)}-\overline{D(C_0)},\qquad
R_b=\frac{\Delta_b}{\overline{D(b)}}.
\]

All averages give equal weight to independent users. No interval filtering, difficulty filtering or post-screening threshold selection is permitted.

### Exact preregistered PASS/KILL gates

**All seven gates are conjunctive. Failure of any gate terminates advancement.**

| Gate | Mandatory PASS requirement | KILL condition |
|---|---|---|
| **G1 — Integrity and accounting** | Exactly 32 calibration and 96 distinct screening users. Exactly 128 consecutive gaps per user. Zero user overlap. Exactly 64 payload bits and 128 total wire bits per block. Zero future-block accesses. Zero accesses to **all 16 locked confirmation holdouts**, including `MIDD2014-Q-CONFIRM4`. | Any violation, any leakage, or unavailable auditable split. |
| **G2 — Exact mechanism validation** | Verify all 792,576 screening-user intervals. Maximum absolute discrepancy between direct and sufficient-statistic scoring \(\le10^{-9}\) per normalized user score. Zero SQLite predicate mismatches against the reference implementation over the frozen threshold tests. Zero inconsistent candidate tie-breaks. | Any discrepancy above tolerance or any predicate mismatch. |
| **G3 — First fail-fast baseline** | Against \(\bar C\), require \(\Delta_{\bar C}\ge0.0005\), \(R_{\bar C}\ge5\%\), and paired user-level 95% CI lower endpoint \(>0\). Actual-history selection must differ from \(\bar C\) on at least 10% of the 672 noninitial blocks. | Failure of any threshold. Stop before expanding the baseline suite. |
| **G4 — Historical-state intervention** | With identical candidate sets and frozen incoming states, actual-history scoring must reduce cross-block loss by at least 10% against local scoring. Replacing actual history with unrelated, block-position-matched calibration histories must eliminate at least 75% of the observed actual-history advantage over local scoring. The first-block history intervention must change exactly zero decisions. | Generic weighting reproduces the effect, the placebo retains over 25%, or the first-block control fails. |
| **G5 — Intuition reversal** | Against a matched 240-candidate gap-MAE selector, require \(\overline E(C_0)\ge1.05\overline E(\mathrm{MAE})\) while \(\overline D(C_0)\le0.90\overline D(\mathrm{MAE})\). Require at least 10 distinct screening users exhibiting this joint direction individually. Also require a real-data, same-budget coordinatewise-dominance reversal witness in at least five distinct users. | Missing aggregate reversal, inadequate independent-user support, or failure to establish the stronger literal intuition. |
| **G6 — Unconditional practical advantage** | Against **every** eligible causal 64-bit competitor listed below, require \(\Delta_b\ge0.0010\) and \(R_b\ge10\%\), using all 8,256 intervals per user. At least 60 of 96 users must improve against the strongest aggregate competitor. | Any competitor violates either improvement threshold, or fewer than 60 users improve. |
| **G7 — Statistical and execution integrity** | Simultaneous paired user-level 95% confidence intervals must have strictly positive lower endpoints for every G6 comparison. The G5 reconstruction and query contrasts must each exclude zero in the required direction. Use the frozen inference protocol below. Complete within 540 CPU-seconds, with zero GPU use and zero confirmation access. | Any CI crosses zero, any budget overrun, any missing compulsory comparison, or any contamination. |

#### Compulsory G6 competitors

1. Four-bit monotone scalar coding optimized for queried maxima.
2. Four-bit ordinary reconstruction-optimized scalar coding.
3. Magnitude-weighted quantization and magnitude-ranked refinement.
4. Local-only 240-candidate selector.
5. Calibration-expected-history selector \(\bar C\).
6. Matched gap-MAE selector.
7. Two-half-block maximum-position refinement.
8. Direct Cartesian-tree/value coding.
9. Direct suffix-maximum stack coding.
10. Integer Rice/DPCM with fully charged bounded-rate fallback.
11. Causal learned RVQ under the same calibration and wire constraints.

All codebooks, escape records, selector information and fallback modes must be accounted for. Fixed-threshold bitmaps must also be reported on their applicable workload. They cannot substitute a restricted threshold task for the primary continuous-threshold objective.

Any \(C_1/C_2\) method utilizing future blocks is a separately labeled privileged diagnostic. Any genuinely causal variant belongs in the competitive gate.

#### Frozen inference protocol

- Resample **users**, preserving every user's complete trajectory and paired codec outcomes.
- Use 20,000 paired bootstrap resamples with a fixed seed.
- For the \(B\) primary G6 comparisons, use Bonferroni-adjusted percentile intervals with tail probabilities \(0.025/B\) and \(1-0.025/B\).
- Use two-sided paired 95% intervals for the prespecified G3 comparison and G5 directional contrasts.
- Freeze all tuning, candidate definitions, tie-breaking and comparator implementations before inspecting screening outcomes.
- Report the complete user-level distribution and the number of favorable users.

The proposed absolute G6 threshold corresponds to one fewer expected incorrect query per thousand uniformly sampled interval-threshold queries. The accompanying 10% relative requirement prevents an easy pass from a poor comparator.

### Execution sequence

| Order | Work | Maximum CPU allocation |
|---|---|---:|
| 1 | Split integrity, bit accounting, exact scoring and SQLite validation | 75 s |
| 2 | Actual versus calibration-expected history, G3 fail-fast | 90 s |
| 3 | Historical-state placebo and reversal witnesses | 90 s |
| 4 | Remaining classical and learned competitors | 225 s |
| 5 | Independent-user inference and final audit | 60 s |
| | **Total** | **540 s** |

The timing allocation is a proposed ceiling. Its feasibility has not been experimentally established.

### Concrete Phase-4 death prediction

**My primary prediction is that Blind-6 dies at G3.**

The 86.82% cross-block interval fraction will overstate the fraction for which current coding choices materially alter historical maxima. A magnitude-aware encoder using calibration-expected suffix distributions will likely reproduce most of the benefit.

Specifically, I predict

\[
R_{\bar C}<5\%
\quad\text{or}\quad
\Delta_{\bar C}<0.0005.
\]

If it survives that test, the next likely killer is maximum-oriented scalar or direct stack coding at G6.

Either failure would be informative. It would show that query-aware maximum allocation explains the apparent advantage without requiring user-specific causal history.

---

## Final disposition

| Disposition | Candidates |
|---|---|
| **ADVANCE** | **Blind-6 only** |
| **DEFER** | Blind-1, Blind-3, Blind-4 |
| **KILL** | Blind-2, Blind-5, Blind-7 |

**No confirmation allocation is authorized by this review.** All 16 locked holdouts remain sealed. Blind-6 earns a tightly bounded DEV falsification experiment and nothing beyond that until every gate passes.