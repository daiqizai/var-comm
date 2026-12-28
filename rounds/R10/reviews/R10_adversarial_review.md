# R10-REV — Independent Blind Adversarial Review

## 1. Executive verdict

**ADVANCE 0 of 7 candidates. DEFER 2. KILL 5.**

I executed the numerical checks using the specified frozen Python 3.10.12 environment, with all scripts supplied through stdin and no temporary files written. I also independently searched the literature and inspected accessible primary sources.

The central finding is that **most of the submitted numerical examples are correct, but their scientific interpretations are substantially weaker than advertised.** Three particularly damaging results emerged.

- **Blind-2** loses to an invertible, causal, rate-one differential encoder on both total factual error and unchanged-suffix adaptation.
- **Blind-5** admits an elementary ACK-conditioned scheduling rule with a provable uniform mean-square contraction guarantee across the entire proposed burst-persistence sweep.
- **Blind-1** has a valid combinatorial result, but ordinary pairwise workload-aware placement exactly reproduces its objective on the submitted workload family.

### Final scorecard

| Rank | Candidate | Sharpness /10 | Baseline resilience /10 | Novelty /10 | Decisive verification /10 | Total /40 | Verdict |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | Blind-1 | 9 | 5 | 6 | 6 | **26** | **DEFER** |
| 2 | Blind-4 | 9 | 3 | 6 | 6 | **24** | **DEFER** |
| 3 | Blind-2 | 9 | 2 | 4 | 9 | **24** | **KILL** |
| 4 | Blind-6 | 8 | 3 | 4 | 6 | **21** | **KILL** |
| 5 | Blind-5 | 8 | 1 | 2 | 9 | **20** | **KILL** |
| 6 | Blind-3 | 7 | 1 | 2 | 8 | **18** | **KILL** |
| 7 | Blind-7 | 8 | 1 | 2 | 6 | **17** | **KILL** |

The two deferred candidates retain potentially valuable scientific questions. Neither currently has an experiment that adequately separates its proposed explanation from the strongest classical alternative.

---

## 2. Audit scope and limitations

The supplied protocol refers to nine empirical laws but enumerates four grouped requirements. I operationalized them as nine checks covering equal forward rate, feedback accounting, causal timing, classical code optimization, receiver-side identifiability, graded losses, finite-scale behavior, mechanistic discrimination, and literature overlap.

The audit included exhaustive finite enumeration where tractable, deterministic probability calculations, numerical integration, spectral calculations, dynamic programming, and classical counterexamples.

Three qualifications matter.

- The workspace contained no benchmark data, trained models, or implementation files. I did not fabricate results for JOB, EMNIST, CartPole, τ²-bench, or audiovisual models.
- Blind-2's larger-block results use deterministic numerical convolution of likelihood distributions. The original two-symbol results and the four-symbol nonlinear counterexample were independently evaluated by count enumeration.
- Literature searches establish relevant overlap and precedence. They cannot establish a universal absence of prior work. Some cited full texts were inaccessible, as identified below.

---

# 3. Candidate-by-candidate hostile review

## Blind-1 — Provenance-aware sub-MDS SQL witness coding

**Score 26/40 — DEFER**

### Mathematical verification

The submitted code passes all four full-reconstruction tests. Every three-packet subset spans all 64 source assignments.

The exact recovered coordinate sets are as follows.

| Surviving packets | Individually recoverable tuples | \(Q_0\) | \(Q_1\) |
|---|---|---|---|
| 01 | 3, 4, 5 | Yes | Yes |
| 02 | 1, 2, 4, 5 | Yes | Yes |
| 03 | 0, 4, 5 | Yes | Yes |
| 12 | 1, 2, 3 | Yes | Yes |
| 13 | 0, 3 | No | No |
| 23 | 0, 1, 2 | Yes | Yes |

All submitted headline calculations reproduce.

| Check | Python result |
|---|---:|
| Systematic MDS optimum | 9/12 |
| Proposed construction | 10/12 |
| Mean over all 720 tuple permutations | 60.000% |
| Permutations achieving 10/12 | 48/720 |
| Relaxed recovery-pattern assignments tested | 117,649 |
| Assignments achieving the relaxed optimum | 180 |
| Maximum relaxed coverage | 10/12 |

The systematic ceiling follows because a data-plus-parity survivor pair cannot identify any additional individual coordinate under the full MDS requirement. The three data-data pairs can each satisfy both queries. The remaining three pairs can each satisfy at most one.

### Upper-bound qualification

I independently enumerated the 63 nonzero binary linear coordinate functionals in a canonical four-packet single-parity representation.

Every individual coordinate's recovery pattern is contained in one of seven maximal patterns consisting of four packet stars and three complementary pair matchings. The exhaustive \(7^6\) relaxation therefore establishes the claimed ceiling for binary linear MDS codes.

The enumeration also supports the coordinate-wise guaranteed-recovery formulation more generally. It does **not**, by itself, establish the same converse for arbitrary nonlinear codes permitting output-value-dependent witness selection. That distinction must be retained in any theorem.

### Lethal classical baseline

A conventional rotated XOR layout with consecutively ordered tuple positions also obtains 10/12.

\[
\begin{aligned}
P_0&=(x_0,x_1),\\
P_1&=(x_2,x_0\oplus x_3\oplus x_5),\\
P_2&=(x_3,x_4),\\
P_3&=(x_5,x_1\oplus x_2\oplus x_4).
\end{aligned}
\]

It uses the same eight bits, zero feedback, four binary XOR operations, and MDS architecture.

More damagingly, for every query in the submitted family, the witnesses form a perfect matching on six vertices. For any recovered tuple set \(S\),

- if \(|S|\geq4\), a witness necessarily exists;
- if \(|S|\leq3\), at most one complete witness can exist.

Consequently, **a pairwise co-access placement objective with a cardinality correction reproduces the exact availability objective.**

I verified that equivalence across all 15 perfect matchings, 180 distinct rotated placements and 90 distinct systematic placements, totaling 4,050 comparisons.

No higher-order provenance reasoning is needed for this example.

### Graded-loss stress test

| Metric | Best systematic | Proposed rotated |
|---|---:|---:|
| Probability of at least one complete witness | 75.00% | 83.33% |
| Mean best-witness fraction recovered | 87.50% | 91.67% |
| Mean fraction of all witnesses recovered | **33.33%** | 27.78% |

The advantage survives one graded metric but reverses under another. The contribution depends materially on the particular downstream utility.

I also tested all six decompositions of the complete six-vertex graph into five perfect matchings. These workloads preserve aggregate pairwise access frequencies while changing witness grouping. Every tested rotated and systematic placement scored exactly 18/30. That stronger intervention produces **zero separation**.

### Literature and decision

Classical encoding-aware degraded-read placement is a substantial predecessor, as illustrated by [Encoding-Aware Data Placement for Efficient Degraded Reads](https://www.cse.cuhk.edu.hk/~pclee/www/pubs/tpds18edp.pdf). Recent adjacent work includes [Fusion, ASPLOS 2025](https://www.cs.princeton.edu/~mfreed/docs/fusion-asplos25.pdf) and [maximally recoverable codes with locality and availability](https://arxiv.org/abs/2505.24573).

I did not locate a direct recent paper establishing this particular SQL-witness construction. That preserves some novelty potential.

**Reason for deferral:** The combinatorial result is real. The proposed demonstration cannot establish that database provenance contributes anything beyond optimized pairwise access placement.

Reconsideration requires a workload with equal tuple and pairwise marginals, genuinely different higher-order witness requirements, and a verified advantage over globally optimized conventional coded placement. The decoder must also receive any workload-dependent layout information within the transmission budget or through a genuinely pre-agreed codebook.

---

## Blind-2 — Interventional source/channel identifiability

**Score 24/40 — KILL**

### Mathematical verification

Both environments yield \(\Pr(Y=1)=0.14\), with correct posterior probabilities 0.125 and 0.875.

The transformed output moments reproduce exactly.

| Environment | \(a\) | \(b\) | Recovered \(p\) | Recovered \(q\) |
|---|---:|---:|---:|---:|
| A | 0.7200 | 0.6912 | 0.020 | 0.125 |
| B | 0.7200 | 0.5400 | 0.125 | 0.020 |

The inversion formulas are correct wherever their denominators are nonzero. Identifiability fails at the relevant degenerate boundaries, including \(p=1/2\) or \(q=1/2\).

The original Bayesian results reproduce.

| Method | Total per-fact error |
|---|---:|
| Passive uncoded | 7.250000% |
| Optimal fixed pilot count | 3.478136% |
| Proposed 64 transformed pairs | 2.593262% |
| Environment-known uncoded oracle | 2.000000% |

The optimum fixed-pilot count is **44**. I evaluated all counts from 0 through 256, charging each missing source fact its Bayesian guessing loss.

### Equal-resource coding attack

I preserved the 128-bit prefix, the unchanged 128-bit suffix, the environment prior, and the 256-use deadline.

| Prefix method | Prefix error | Suffix error | Total error |
|---|---:|---:|---:|
| Proposed two-bit kernel | 2.6884% | 2.4982% | 2.5933% |
| Four-bit polar transform | 2.4150% | 2.2114% | **2.3132%** |
| Eight-bit polar transform | 2.1486% | 2.1167% | **2.1326%** |
| Four-bit causal differential transform | 2.3560% | 2.1963% | **2.2762%** |
| Eight-bit enumerative unequal-protection code | 2.2549% | 2.0976% | **2.1763%** |
| Four-bit nonlinear permutation | 1.2984% | 2.0401% | **1.6693%** |

The most important counterexample is the strictly causal differential encoder. Within every four-symbol block it emits

\[
(S_1,\ S_1\oplus S_2,\ S_2\oplus S_3,\ S_3\oplus S_4).
\]

It requires no source look-ahead, no pilots, no feedback, and no extra channel uses. It dominates both submitted endpoints.

The conventional polar comparison is particularly damaging because the proposed two-symbol mapping is itself a polar kernel up to coordinate conventions.

I exhaustively tested all 24 invertible two-bit permutations. They produced just two performance classes in this experiment, corresponding to the passive and proposed results.

### Universal source compression plus FEC

I separately evaluated eight-symbol blocks ranked by source Hamming weight, with deterministic tie-breaking, assigning the 16 lowest-weight ranks to an extended \([8,4,4]\) Hamming code.

Two variants were tested.

- A strict separated implementation uses four source-index bits and four redundancy bits, charging overflow errors explicitly.
- A bijective implementation assigns the remaining source words to the remaining channel words, providing unequal protection without overflow.

| Implementation | Total error |
|---|---:|
| Strict separated coding with charged overflow and causal pipeline | 3.0336% |
| Bijective unequal protection, block available | 2.1763% |
| Bijective unequal protection with charged causal pipeline | **2.3311%** |

The causal pipeline charges eight startup pilot uses and eight omitted source positions. Its unchanged suffix still achieves 2.0956% error.

The strict separated baseline loses here. The stronger unequal-protection and causal differential baselines win. This distinction matters because a failed compression baseline cannot establish the proposed method's superiority.

### Additional falsification

The four-bit nonlinear permutation leaves \(0000\) and \(1111\) unchanged and complements every other word. It is invertible and needs four-symbol block availability. Its exact enumeration produces 1.669252% total error.

This also demonstrates why the 2% uncoded oracle is not a lower bound for coded communication.

The proposed 64-pair allocation is itself suboptimal for overall loss. With 96 transformed pairs, total error falls to 2.456872%, although the unchanged suffix then becomes shorter.

Natural source correlation presents another failure mode. With a known source lag-one correlation of 0.5, the two environments yield distinct uncoded adjacent sign moments of 0.54045 and 0.72000. Passive identification becomes possible.

### Literature and decision

Relevant precedents include [universal denoising under channel uncertainty](https://arxiv.org/abs/cs/0504060), [PAC codes for joint source-channel coding](https://arxiv.org/abs/2308.05472), [Liu et al. on label-noise identifiability](https://proceedings.mlr.press/v202/liu23g), and [2025 adaptive source-channel coding](https://arxiv.org/abs/2508.07958).

The cited [constructive-abstractions paper](https://arxiv.org/abs/2612.05427) exists. Its full-text SNR assumptions could not be independently confirmed through the available retrieval interface.

**Immediate kill.** The identifiability calculation is correct. The claimed mechanism is subsumed by conventional invertible precoding, and a strictly causal classical alternative dominates both primary outcomes.

---

## Blind-3 — Communicate what the robot cannot discover

**Score 18/40 — KILL**

The submitted numerical result assumes independent **uniform** binary variables. Independence alone is insufficient.

I enumerated all seven nonconstant binary partitions up to output-label complementation, optimizing the receiver's probe and terminal decisions conditionally.

| Partition class | Count | Late cost | Early cost |
|---|---:|---:|---:|
| Send \(G\) | 1 | 2.00 | 0.20 |
| Send \(M\) | 1 | 0.50 | 0.50 |
| Send XOR | 1 | 2.50 | 0.20 |
| Singleton versus three states | 4 | 1.25 | 0.40 |

The claimed lower envelope is correct.

\[
J^*(p)=\min\{0.5,\;2-1.8p\}.
\]

The crossover is exactly \(5/6\).

### Noise and graded-loss attack

For a symmetric tactile probe error probability \(\epsilon\), the send-\(G\) crossover becomes

\[
p^*=\frac{1.5}{1.8-4\epsilon},
\]

in the regime where probing is preferable.

| Probe error | Crossover |
|---:|---:|
| 0% | 0.833333 |
| 5% | 0.937500 |
| 7.5% | 1.000000 |
| 8% | No strict reversal |

At 8% probe error, exhaustive enumeration confirms that sending \(M\) remains optimal throughout the entire sweep.

Additional checks found that:

- Replacing classification error with posterior-mean squared loss moves the crossover to 0.9375.
- With binary correlation 0.8, sending \(M\) costs only 0.1, eliminating the reversal.
- For independent uniform continuous variables on \([-1,1]\), comparing the analogous one-bit sign encoders under squared loss gives a different crossover of approximately 0.661765.

### Classical absorption

The exact optimal receiver is the ordinary value-of-information recursion

\[
V(b)=\min\left\{
R(b),\;
c+\mathbb E_o[R(b_o)]
\right\}.
\]

Optimizing the encoder's partition against that recursion gives the submitted solution directly.

The essential architecture is already covered by classical [source coding with a side-information vending machine](https://arxiv.org/abs/0904.2311) and [causally controllable side information](https://arxiv.org/abs/1301.0926). The cited [2026 active-sensing paper](https://arxiv.org/pdf/2605.22988) and [goal-oriented exploration and exploitation paper](https://arxiv.org/pdf/2509.11467v4) do not rescue the novelty claim.

**Immediate kill.** The crossover is mathematically sound, fragile under modest probe noise, and exactly predicted by the strongest classical baseline.

---

## Blind-4 — Topological nucleation and generative decoding

**Score 24/40 — DEFER**

### Mathematical verification

For outward normal velocity \(v_n=v_0-D_{\mathrm{eff}}\kappa\),

\[
\dot A=\int_{\partial\Omega}v_n\,ds
=v_0P-2\pi D_{\mathrm{eff}}\chi.
\]

Both proposed geometries have area \(2\pi r^2\) and perimeter \(4\pi r\).

Their predicted rates are

\[
\dot A_{\mathrm{disks}}=4\pi rv_0-4\pi D_{\mathrm{eff}},
\qquad
\dot A_{\mathrm{annulus}}=4\pi rv_0.
\]

The difference is exactly \(-4\pi D_{\mathrm{eff}}\) under the asserted sharp-interface law.

The disk critical radius is correct for positive \(v_0\).

One important qualification is that spatially varying forcing generally gives an integral of the local forcing-dependent velocity over the interface. It does not automatically reduce to a common \(v_0P\). Nonuniform erased evidence can therefore invalidate the matched-geometry cancellation.

### Direct MBO counterexperiment

I numerically evaluated Gaussian heat evolution followed by thresholding using noncentral chi-square disk integrals and root finding. This avoids pixel-grid artifacts in the primary numerical test.

With \(D=1\), zero driving force and unit time step, the predicted continuum gap is \(-12.566371\).

| Radius | Disk area change | Annulus area change | Gap divided by \(-4\pi\) |
|---:|---:|---:|---:|
| 4 | −12.8726 | +0.9562 | 1.10046 |
| 8 | −12.6342 | +0.1383 | 1.01640 |
| 16 | −12.5829 | +0.0303 | 1.00372 |
| 32 | −12.5705 | +0.0073 | 1.00091 |
| 64 | −12.5674 | +0.0018 | 1.00023 |

**The classical MBO baseline reproduces the proposed defining signature to approximately 0.023% relative error at radius 64.**

I also tested rasterized Gaussian thresholding and exact binary Potts min-cut optimization. The discrete outcomes show substantial grid-scale dependence, including complete interface pinning for some Potts penalties and radii.

### Mechanistic problem

The two hypotheses are compatible.

A learned decoder can exhibit effective surface tension while implementing dynamics indistinguishable from repeated Gaussian smoothing and thresholding. Observing the Euler-characteristic coefficient would support both explanations simultaneously.

The proposed matched pair is nevertheless an unusually clean and useful diagnostic. Its scientific value survives as a possible characterization of learned receiver dynamics.

### Literature and decision

The cited [December 2026 diffusion phase-transition paper](https://arxiv.org/pdf/2612.26027) concerns mean-field magnetization and correlation-dependent transitions. I confirmed that its use of curvature concerns a different quantity.

Relevant adjacent results include [Neural networks for threshold dynamics reconstruction](https://www.aimsciences.org/article/doi/10.3934/ipi.2025023) and [2025 MBO convergence to mean-curvature flow](https://arxiv.org/abs/2508.09064).

**Defer.** A revised experiment needs a second prediction on which calibrated classical smoothing and the proposed learned-receiver mechanism genuinely disagree. It must also specify the channel observation model, decoder time normalization, and interface-width regime before examining held-out shapes.

This candidate retains the strongest physical-law diagnostic in the round.

---

## Blind-5 — Burst-sensitive unstable latent assignment

**Score 20/40 — KILL**

### Spectral verification

All central numerical claims reproduce.

| Quantity | Recomputed value |
|---|---:|
| \(\rho(DP_B)\) | 0.400000 |
| \(\rho(DP_A)\), \(q=0.8\) | 0.801992851 |
| Fast → A | 1.355367919 |
| Slow → B | 0.441000000 |
| Fast → B | 0.676000000 |
| Slow → A | 0.884197119 |
| Fast → A instability crossing | 0.577700256 |

Two additional thresholds are important.

- The two channel growth factors become equal at \(q=0.325\).
- The reversed static assignment loses slow-mode stability at \(q=0.906662607\).

The submitted \(0.5777\) threshold is specifically an instability crossing. It is not the assignment-preference crossover.

### Lethal baseline 1 — Previous ACK only

Assign the fast mode to A following an A success and to B following an A erasure.

At \(q=0.8\), exact spectral evaluation yields

| Mode | Static reversed | Previous-ACK switching |
|---|---:|---:|
| Fast | 0.676000 | **0.572630** |
| Slow | 0.884197 | **0.883195** |

This elementary policy improves **both** asymptotic factors. It requires only the existing feedback and a shared routing rule.

Even deterministic period-two alternation without feedback stabilizes both modes at \(q=0.8\), giving factors approximately 0.863688 and 0.563441.

### Lethal baseline 2 — Uniform stability proof

Let \(F=e_1^2\), \(S=e_2^2\), and define the predicted pre-transmission squared widths

\[
U=1.69F,\qquad V=1.1025S.
\]

Consider the causal rule that assigns the larger of \(U,V\) to B and the smaller to A.

Channel B has expected squared contraction 0.4. Even allowing A's conditional erasure probability to equal one,

\[
\mathbb E[F'+S'\mid F,S]
\leq0.4\max(U,V)+\min(U,V).
\]

Dividing by \(F+S\) and maximizing over the two linear regions gives

\[
\max\left\{
0.676,\;
0.441,\;
\frac{1.4}{1/1.69+1/1.1025}
\right\}
=0.934114593<1.
\]

The true one-step conditional-MSE scheduler can only improve this bound.

**Therefore both modes are mean-square stable under the myopic scheduler for every admissible burst persistence in the submitted model.**

This result needs no estimate of \(q\). The already-budgeted ACKs suffice to maintain shared widths and routing decisions.

### Exact finite-horizon dynamic programming

I implemented the Bellman recursion using the previous A state and the difference in cumulative successful refinements. The initial squared widths are one, and terminal loss is their sum. Channel B is independent, and A starts in stationarity.

| Horizon | Static naive | Static reversed | Myopic | Optimal switching DP |
|---:|---:|---:|---:|---:|
| 4 | 0.559709 | 0.303351 | 0.148110 | **0.145387** |
| 8 | 1.682204 | 0.098746 | 0.020793 | **0.019809** |
| 16 | 19.133390 | 0.022492 | 0.000697 | **0.000660** |
| 32 | 2481.459 | 0.002877 | \(9.236\times10^{-7}\) | **\(8.362\times10^{-7}\)** |
| 64 | \(4.174\times10^7\) | \(5.598\times10^{-5}\) | \(1.602\times10^{-12}\) | **\(1.436\times10^{-12}\)** |

Allowing both channels to repeat one refinement bit further lowers the 32-step optimal terminal loss to \(8.344\times10^{-7}\).

### Finite-scale failure

Capping each terminal squared-width loss at one changes the 32-step naive cost from 2481.459 to 0.009837. The reversed assignment then costs 0.000356.

Thus the dramatic explosive divergence is heavily dependent on the unbounded multiplicative error model. The model also contains no process noise, so successful policies eventually drive the width toward zero.

### Literature and decision

The directly relevant classical literature already includes [multiple-system remote estimation over multiple Markov fading channels](https://arxiv.org/abs/2104.04181), [semi-Markov fading channels](https://arxiv.org/abs/2203.16826), and [2025 jointly optimal remote-estimation policies](https://arxiv.org/abs/2512.21630).

I also checked the submitted [finite-alphabet action-risk paper](https://arxiv.org/pdf/2612.26515) and [Markov-jump MPC paper](https://arxiv.org/pdf/2612.10735). Their narrower differences do not establish novelty against the stronger scheduling literature.

**Immediate kill.** This candidate suffers the strongest classical dominance in the round. An elementary equal-resource controller eliminates the proposed instability transition across the entire parameter sweep.

---

## Blind-6 — Weakest-precondition tool-agent feedback

**Score 21/40 — KILL**

### Exhaustive verification

I enumerated every ordered pair of Boolean repair functions, with optimal conditional decoding and feedback selection under each dependency restriction.

The claimed percentages require independent, uniform branch bits \(A,B\), an assumption that should be explicit.

| Feedback family | Minimum error | Repair-function pairs attaining minimum |
|---|---:|---:|
| ACK only | 25.0% | 46,848 |
| Branch only | 12.5% | 48 |
| Joint | 0.0% | 16 |

The submitted decoding equations are correct.

The disclosed pre-coding caveat also reproduces.

| Turn-1 transmissions | Best branch-only error |
|---|---:|
| \(X,Y\) | 12.5% |
| \(X,X\oplus Y\) | 12.5% |
| \(X\oplus Y,X\oplus Y\) | 0% |

The last alternative is inadmissible under genuinely independent online tool emission. It should remain excluded from the primary comparison.

### Classical absorption

The optimal policy has a direct elementary interpretation.

The receiver requests the coefficient of the missing variable. The sender returns one of two linear forms. The receiver subtracts its known contribution.

This is already a complete linear interactive function-computation protocol. It achieves exactly the same zero error, causality, feedback rate, and forward rate.

No additional weakest-precondition machinery is necessary.

### Predicate perturbation

I repeated the exhaustive search after replacing the target with ordinary nonlinear Boolean predicates. Write \(U=AX\), \(V=BY\).

| Decision predicate | ACK only | Branch only | Joint |
|---|---:|---:|---:|
| \(Z\oplus U\oplus V\) | 25.00% | 12.50% | 0.00% |
| \(Z\oplus(U\land V)\) | 6.25% | **0.00%** | 0.00% |
| \(Z\oplus(U\lor V)\) | 18.75% | 12.50% | 6.25% |
| \(Z\lor U\lor V\) | 9.375% | 4.6875% | 3.125% |
| \(Z\land(U\lor V)\) | 3.125% | **1.5625%** | 1.5625% |

Two of four alternative predicates eliminate the joint-feedback advantage completely.

The proposed XOR repair rule also incurs 2.5% error with a 5% feedback-bit flip probability.

### Literature and decision

The appropriate classical references include [Ma and Ishwar's interactive function computation](https://arxiv.org/abs/0801.0756), [index coding with coded side information](https://arxiv.org/abs/1501.00077), and [2026 wireless linear computation broadcast](https://arxiv.org/abs/2608.05692).

The supplied [τ²-bench reference](https://arxiv.org/abs/2506.07982) establishes an available agent environment. It does not establish the prevalence of the required causal and algebraic structure.

**Immediate kill.** The communication separation is genuine under the stipulated restrictions. The claimed imported mechanism contributes no demonstrated advantage over elementary interactive linear computation, and the separation is highly predicate-dependent.

---

## Blind-7 — Third-symbol audiovisual catastrophe

**Score 17/40 — KILL**

### Mathematical verification

The numerical example is correct.

| Quantity | \(V_1\) | \(V_2\) |
|---|---:|---:|
| Entropy in bits | 1.151914 | 1.151914 |
| Visual maximum | 0.69 | 0.69 |
| Visual winner | /ga/ | /ga/ |
| \(v_d/v_b\) | 5 | 5 |
| \(a^\top v\) | 0.1080 | 0.0296 |
| Exact \(\pi^*\) | 0.798611 | 0.951987 |
| Winner at \(\pi=0.9\) | /da/ | /ba/ |

The full score vectors are

\[
s_1=(0.2016,\;0.2600,\;0.02584,\;0.00136),
\]

\[
s_2=(0.09792,\;0.0728,\;0.02584,\;0.0100).
\]

The fixed-exponent log-linear pooling claim is also correct. Its /da/-to-/ba/ odds are identical across the pair.

### Exact classical equivalence

Define

\[
w=
\sigma\left(
\log\frac{\pi}{1-\pi}+\log K+\log(a^\top v)
\right).
\]

Then the normalized BCI output is exactly

\[
P(y\mid a,v)
=(1-w)a_y+
w\frac{a_yv_y}{a^\top v}.
\]

This is a logistic compatibility gate followed by a mixture of auditory and product-fusion predictions.

I tested the identity on 10,000 randomly generated posterior pairs.

| Check | Result |
|---|---:|
| Maximum probability discrepancy | \(3.33\times10^{-16}\) |
| Argmax disagreements | 0/10,000 |

The proposed inexpensive competing explanation can therefore implement the complete mechanism exactly using the same inputs.

There is an even simpler classifier for the submitted pair. With \(v_d=5v_b\) and \(\pi=0.9\), /da/ beats /ba/ precisely when

\[
v_b>0.0220306513.
\]

A single threshold separates the two examples.

### Continuous-loss check

The normalized probabilities of the true auditory category are approximately 0.41244 and 0.47405. Their negative log losses are approximately 0.88567 and 0.74644 nats.

The dramatic categorical flip corresponds to a much smaller continuous change in confidence.

### Missing communication intervention

The dossier specifies no actual packet representation, event-binding bit encoder, transmission rate, or causal method for obtaining the proposed posterior manipulation.

For example, transmitting an arbitrary four-class posterior quantized in 0.01 increments requires choosing among 176,851 compositions, corresponding to 18 fixed-length bits. The proposed concept does not establish how a binding bit changes those transmitted observations at equal cost.

### Literature and decision

The original [Magnotti and Beauchamp causal-inference model](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1005229) provides direct conceptual precedence.

Recent overlap is unusually substantial.

- [2024 neural audiovisual McGurk experiments](https://arxiv.org/abs/2411.05715).
- [2026 AV-HuBERT audiovisual conflict analysis](https://arxiv.org/abs/2601.15869).
- [2026 plug-and-play Bayesian causal fusion](https://arxiv.org/pdf/2609.36441).

I confirmed that the last paper implements a common-cause decision layer above frozen audiovisual models, although its task is spatial localization rather than phonetic recognition.

**Immediate kill.** The example is mathematically elegant, but its principal competitor is algebraically equivalent, published overlap is severe, and the communication intervention remains unspecified.

---

# 4. Cross-candidate strong-baseline audit

| Candidate | Most damaging baseline | Outcome |
|---|---|---|
| Blind-1 | Pairwise co-access optimization with recovered-set cardinality correction | Exactly reproduces submitted workload objective |
| Blind-2 | Causal four-symbol differential encoder | Strictly improves both endpoints |
| Blind-3 | Optimal value-of-information recursion | Exactly reproduces crossover |
| Blind-4 | Gaussian MBO threshold dynamics | Reproduces defining curvature signature |
| Blind-5 | ACK-conditioned myopic scheduling | Uniform contraction below 0.934115 |
| Blind-6 | Linear interactive function computation | Identical zero-error protocol |
| Blind-7 | Logistic compatibility gate | Algebraically identical probability distribution |

Three different failure categories emerge.

**Classical dominance:** Blind-2 and Blind-5.

**Classical equivalence with insufficient independent mechanism:** Blind-3, Blind-6, and Blind-7.

**Potentially meaningful scientific question with inadequate hypothesis discrimination:** Blind-1 and Blind-4.

---

# 5. Final selection and Phase-4 disposition

## ADVANCE — None

No candidate earns an unconditional Phase-4 allocation. Consequently, there are no advancement PASS/KILL gates to preregister in this round.

## DEFER — Blind-1 and Blind-4

These candidates merit reconsideration only after resolving their respective identification problems.

| Candidate | Required prerequisite before reconsideration |
|---|---|
| Blind-1 | A verified higher-order workload separation that survives optimized pairwise coded placement, matched tuple and pairwise marginals, and complete metadata accounting |
| Blind-4 | A pre-specified quantitative prediction that distinguishes learned receiver dynamics from independently calibrated MBO, Gaussian thresholding and Potts alternatives |

## KILL IMMEDIATELY — Blind-2, Blind-3, Blind-5, Blind-6, Blind-7

The present formulations should be retired. Additional benchmark scale alone would not resolve their demonstrated classical absorption or dominance.

**Final reviewer recommendation: preserve all three advancement slots.** The strongest result of Round 10 is the discovery of several inexpensive classical counterexamples, particularly the uniform scheduling stability proof for Blind-5 and the strict causal coding counterexample for Blind-2. Those should become mandatory baselines in subsequent rounds.