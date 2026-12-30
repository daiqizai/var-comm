# Adversarial theory review — R59 manuscript

**Recommendation: REJECT in its present form.** The principal numerical results are reproducible, and the switching-band formulas are substantially correct. However, Appendix A contradicts the probability model, Theorem 3 contains two incomplete proofs, and Theorem 1 overstates the operational meaning of its switching band.

All checks were read-only. I independently recomputed the exact rational gains, finite-horizon distributions, Gaussian limit, and eight Iso-1V perturbations.

File citations below are relative to `paper/sections/` unless otherwise indicated.

## A. Top 3 Reject-Risk Issues

### P0 — Appendix A uses invalid probability distributions

**Evidence:** `09_appendix.tex:12–19` versus `02_system_model.tex:36–50` and `04_theory.tex:142`.

| Probability | Section II | Appendix A | Required |
|---|---:|---:|---:|
| \(P_E(000)\) | \(11/32\) | \(9/32\) | \(11/32\) |
| \(P_O(000)\) | \(9/32\) | \(7/32\) | \(9/32\) |
| Total mass, either law | 1 | \(30/32\) | 1 |

This is a fundamental internal contradiction. Appendix A's distributions are invalid measures of probability and imply an incorrect outage likelihood ratio \(7/9\), contradicting Theorem 3's \(9/11\).

The switching-band algebra survives accidentally because \(f(000;w)=0\). The history likelihood, covariance and TV calculations depend on the correct outage mass.

**A second false statement occurs at `09_appendix.tex:31–33`.** The appendix asserts that *any policy* using summary \(\mathcal S\) achieves \(|K|\mathrm{TV}/64\).

A constant policy is an immediate counterexample. Its centered gain is zero even when \(K\ne0\) and \(\mathrm{TV}>0\). Equality requires a Bayes-optimal policy.

**Reviewer verdict:** The appendix currently undermines confidence in the entire analytical validation.

---

### P1 — Theorem 3 does not establish its two principal claims rigorously

**Evidence:** `04_theory.tex:126–145`, `02_system_model.tex:52–57`, `paper/main.tex:35`.

#### 1. Minimal sufficiency is asserted through an insufficient criterion

Fisher–Neyman factorization establishes sufficiency. The manuscript provides no minimality argument.

The missing proof is short. Two histories have identical likelihood ratios precisely when

\[
3^{\Delta D}(11/9)^{\Delta E}
=3^{\Delta D-2\Delta E}11^{\Delta E}=1.
\]

Unique prime factorization forces \(\Delta E=\Delta D=0\). The likelihood-ratio characterization of minimal sufficiency then establishes the result.

The abstract's stronger assertion that exact sufficiency **requires two dimensions** is false. The scalar LLR itself is sufficient. Even an integer scalar \(D+(2H+1)E\) encodes the pair injectively.

The defensible result concerns the number of distinguishable likelihood-ratio states, \((H+1)^2\), and the loss incurred by discarding \(E\).

#### 2. The local-CLT-to-TV argument is incomplete

`04_theory.tex:142` incorrectly states that

\[
Z_H=(S_H-H\mu)/\sqrt H
\]

lives on \(\mathbb Z^6\). Its supporting lattice is

\[
(\mathbb Z^6-H\mu)/\sqrt H.
\]

More importantly, discrete distributions and continuous Gaussian distributions are mutually singular. The direct appeal to Scheffé's lemma does not establish the displayed TV limit. Common dominating densities or an explicit lattice summation argument are missing.

Additional errors at `04_theory.tex:131–145` include:

- Seven mask vectors are nonzero, although six selected vectors suffice as a basis.
- The displayed row ordering gives reversal matrices on the diagonal blocks, contradicting the claimed unit diagonal. The determinant \(+1\) remains correct.
- The covariance difference also occurs among distinct pair-product coordinates.
- The attribution of the finite-horizon peak to skewness is unsupported. Enumeration establishes nonmonotonicity, without identifying its cause.

**Reviewer verdict:** The numerical limit is correct, but the manuscript has yet to prove it adequately.

---

### P2 — Theorem 1 conflates algebraic, oracle and operational switching regions

**Evidence:** `02_system_model.tex:10,62–78`, `04_theory.tex:27–60,73–79`, `09_appendix.tex:31–35`.

#### 1. The proof contains a false equality

At `04_theory.tex:79`, the manuscript uses

\[
\min_{\pm}|\pm A-B|=\max(0,A-|B|).
\]

The correct identity is

\[
\min_{\pm}|\pm A-B|=\big|A-|B|\big|.
\]

The manuscript's equality holds only inside the opposing-sign region, including its boundary. The final oracle triangle is nevertheless correct.

#### 2. The physical-width claim lacks a domain restriction

Section II requires \(w>0\). Theorem 1 permits arbitrary real-valued utilities and roots.

For example, take

\[
u=(0,1,1,1,1,1,2,0).
\]

Then \(a=1,b=0,c=-2,K=-1\), giving

\[
w_E=-17/16,\qquad w_O=-19/16,\qquad W=1/8.
\]

The entire band is inaccessible under the stated application model. Its operational width is zero.

All 231 valid R53 geometries have positive roots, so this counterexample concerns the theorem's claimed generality.

#### 3. Oracle switching does not guarantee finite-history adaptation

The manuscript would benefit substantially from distinguishing these two regions mathematically.

For Full and \(D\), the attainable likelihood-ratio extrema are \(3^{-H}\) and \(3^H\). Consequently, strict positive Bayes gain over the best static action requires

\[
\boxed{
|w-w_{\mathrm{mid}}|
<
\frac{W}{2}\frac{3^H-1}{3^H+1}
}
\]

for \(K\ne0\).

For example, with the R53 unit-utility counterexample and \(H=1\), \(w=11/64\) lies inside the oracle band. Its tilted threshold is \(7\), exceeding the maximum attainable LR of \(3\). The adaptive gain is exactly zero.

This distinction directly strengthens the manuscript's central communications contribution.

#### 4. Missing decision-theoretic assumptions

The factorization at `04_theory.tex:75` requires the future mask to be conditionally independent of the observed history given a common persistent environment. The utility vector must also be fixed for the decision problem.

The manuscript should explicitly distinguish population-optimal static selection from development-frozen `Static(dev)`. The centered identity does not automatically transfer to mismatched evaluation utilities.

---

## B. Verified Exact Checks

### 1. Algebra and signs

| Check | Verdict | Evidence |
|---|---|---|
| \(u(0)=0\), mask indexing and four nonzero differences | PASS | `02_system_model.tex:12–31` |
| Matched moments, covariance \(1/8\), correlation \(1/2\), parity perturbation | PASS | `02_system_model.tex:36–50` |
| \(K=a-2b+c=3u_1-3u_2+u_3\) | PASS | `04_theory.tex:9–23` |
| Both affine advantages and \(\Delta_O-\Delta_E=K/16\) | PASS | `04_theory.tex:29–35,65–71` |
| Roots, signed width, unsigned width and midpoint denominators | PASS | `04_theory.tex:35–42` |
| Centered regrets \(\pm K/32\) and optimal gain \(|K|\mathrm{TV}/64\) | PASS | `04_theory.tex:43–49,73–77` |
| Final oracle triangle | PASS | `04_theory.tex:50–54` |
| Off-midpoint regret magnitudes and \(K<0\) inequality reversal | PASS | `04_theory.tex:55–60`, `09_appendix.tex:35` |
| Both gradient vectors | PASS | `04_theory.tex:91–96` |
| Fixed-\(a\) finite differences and unsigned compression criterion | PASS | `04_theory.tex:97–103` |
| Constrained iso-\(u_3\) substitution and derivatives | PASS | `04_theory.tex:104–116` |
| Negative \(K\) distinguished from global supermodularity | PASS | `07_objectron_reinforcements.tex:24` |

I checked 350 additional analytical cases spanning positive, negative and zero curvature, band interiors, boundaries and exterior weights. The final oracle and tilted-gain formulas passed.

The numerical slope guard is correctly \(a/2>10^{-12}\), equivalently \(a>2\times10^{-12}\). The separate \(u_1>10^{-12}\) normalization guard is appropriate. Neither condition implies the other under arbitrary asymmetry.

### 2. R53-C1 v2 independent reproduction

Evidence directory: `experiments/R53-C1_bifurcation_theory_horizon_synthesis/v2/`.

| Verification | Independent result |
|---|---:|
| Fold-pair geometries | 240 |
| Valid geometries | 231 |
| Invalid slope cases | 9 |
| Valid negative-\(K\) cases | 3 |
| Exact centered-gain identities | **8,547/8,547** |
| Pooled geometry rows and gradients | **10/10** |
| VGGT-L attention marginal ratios | \(5.9306,\ 44.4108,\ 52.2119\) |
| Maximum pair-identity discrepancy | \(0.00910107\) nat |

These agree with `r53_c1_v2_summary.json:10–28` and `r53_c1_v2_theorem_geometry.csv:2–11`.

The R53 checks validate specific rational identities. `04_theory.tex:4` overstates their coverage by suggesting that all subsequent finite-precision claims have received equivalent symbolic verification.

### 3. Horizon enumeration

I independently recomputed all 20 Full, \(D\), and \(E\) distributions using integer probability masses. Every reported value agrees with `r53_c1_v2_exact_tv_horizons.csv:2–21`.

| \(H\) | Full TV | \(D\) TV | \(D/\mathrm{Full}\) | Six TV | \(D\) bits |
|---:|---:|---:|---:|---:|---:|
| 4 | .487305 | .452133 | 92.78% | .480713 | 4 |
| 8 | .650116 | .621395 | 95.58% | .568111 | 5 |
| **9** | .681256 | .651375 | 95.61% | **.575187** | 5 |
| 10 | .704497 | .678207 | 96.27% | .573200 | 5 |
| 11 | .729388 | .702377 | 96.30% | .574672 | 5 |
| **16** | .814643 | .794166 | **97.49%** | .563393 | **6** |
| 24 | .895323 | .880615 | 98.36% | .547624* | 6 |
| 32 | .939041 | .928584 | 98.89% | .537876 | 7 |
| 48 | .978270 | .973139 | 99.48% | .529020* | 7 |
| **64** | .991953 | .989507 | **99.75%** | .525142* | **8** |
| \(\infty\) | 1 | 1 | 100% | .514901 | — |

\* New independent exact calculations for the three blank Six entries in `04_theory.tex:167–170`. These values are absent from R53 v2.

I also verified the exact Six support size

\[
|\mathcal S_H|
=\binom{H+7}{7}-\binom{H+3}{7},
\]

giving 194,769 states at \(H=16\), 8,656,417 at \(H=32\), and 460,242,497 at \(H=64\).

The \(H=9\) maximum holds across the enumerated grid. A global maximum over every positive integer remains unproved.

**Important:** The abstract correctly distinguishes six-bit retention at \(H=16\) from eight-bit retention at \(H=64\). The latter is not a fixed-six-bit result.

### 4. Gaussian local-CLT constants

Independent covariance construction and deterministic characteristic-function inversion reproduce:

| Quantity | Recomputed |
|---|---:|
| \(\lambda_{\min}(\Sigma_E)\) | 0.01433183546 |
| \(\lambda_{\min}(\Sigma_O)\) | 0.02178826132 |
| Maximum covariance difference | \(1/16\) |
| \(\mathrm{TV}_\infty\) | **0.514900773508085** |
| Asymptotic Bayes accuracy | **75.7450386754%** |
| \(\ln3/\ln(11/9)\) | 5.474702154 |

The numerical claims at `04_theory.tex:130–145` pass. The limit is asymptotic and does not bound finite-horizon TV from above.

### 5. Attribution and cross-references

The general novelty boundary is appropriate. [Blackwell (1953)](https://doi.org/10.1214/aoms/1177729032), [Le Cam (1964)](https://doi.org/10.1214/aoms/1177700372), and [Torgersen (1991)](https://doi.org/10.1017/CBO9780511666353) are appropriate classical anchors.

Two qualifications remain:

- `05_related_work.tex:7,27` should restrict TV-proportional value to symmetric binary regret. Equal priors alone are insufficient.
- [van Rooyen (2026), §§4.1–4.2](https://arxiv.org/html/2611.00510v1#S4.SS1) indeed presents a normalization ambiguity. Section 4.1's maximization gives \(\mathrm{TV}/2\) under the manuscript's convention, while §4.2's \(\phi(x)=|x-1|\) gives \(2\mathrm{TV}\). Cite both sections and retain the self-contained derivation.

**Cross-reference audit:** All 69 source labels, 73 reference occurrences, and 24 bibliography keys resolve. All 164 internal PDF destinations checked resolve. No duplicate labels were found.

The substantive exception is `09_appendix.tex:1–44`. Its heading promises extended derivations of Theorems 1–3, yet contains no Theorem 3 derivation.

### 6. Iso-1V numerical precision

All eight perturbation identities independently pass exact rational verification on the archived utilities.

However, `paper/main.tex:35` and `09_appendix.tex:44` claim a residual bound of \(\le2.34\times10^{-17}\). The actual maximum is

\[
2.3418766925686896\times10^{-17},
\]

recorded in `experiments/R58-M12_objectron_dev_lock/rehearsal_dev_calib/summary.json:7495`.

Report either \(\approx2.34\times10^{-17}\) or \(\le2.35\times10^{-17}\). Reserve “bit-exact” for the verified singleton parity.

## C. Concrete Minimal Evidence-Based Fixes for R60

| Priority | Required revision |
|---|---|
| **P0** | Correct both Appendix A outage probabilities and assert normalization explicitly. Replace “any policy” with “any Bayes-optimal policy.” |
| **P1** | Complete the minimal-sufficiency argument using prime-factor uniqueness. Remove the claim that two-dimensional representation is necessary. |
| **P1** | Insert a rigorous lattice-to-TV proof in Appendix A, with a specific multivariate local-CLT reference. |
| **P1** | Replace the false minimum identity and distinguish oracle width, positive-weight feasible width and finite-history decision width. |
| **P1** | State conditional independence, persistent environment, utility conditioning, best-static comparator and exact tie handling. |
| **P2** | Remove unsupported skewness attribution. Complete the three missing Six values after independent author-side reproduction. |
| **P2** | Narrow the classical attribution, numerical-verification scope and machine-precision language. |

### Minimal replacement for the local-CLT proof

Define lattice-cell densities \(q_{\theta,H}\) equal to

\[
H^3P_\theta(S_H=s)
\]

on each six-dimensional cell of side \(H^{-1/2}\) anchored at \((s-H\mu)/\sqrt H\).

The common cell partition preserves TV exactly:

\[
\mathrm{TV}_H
=\tfrac12\int |q_{E,H}-q_{O,H}|\,dx.
\]

The multivariate lattice local CLT gives pointwise convergence to the corresponding Gaussian densities. Each cell density integrates to one, so Scheffé's lemma yields \(L^1\) convergence and hence the claimed TV limit.

This closes the principal asymptotic proof gap.

### Minimal replacement for the oracle-gain proof

Use the globally valid identity

\[
G_{\mathrm{Oracle}}(w)
=\frac{|\Delta_E|+|\Delta_O|-|\Delta_E+\Delta_O|}{4}.
\]

Substitution immediately recovers the stated triangle without an invalid intermediate equality.

### Tie-breaking must be explicit

Choose \(\AAA\) whenever

\[
P_E(s)\Delta_E+P_O(s)\Delta_O\ge0.
\]

This agrees with the archived implementation in `experiments/R54-LOCK_bifurc_confirm_protocol/bifurc_core.py:460–469`.

At \(H=16\), exact midpoint ties have probability **1.6951% for Full, 7.4757% for \(D\), and 3.2982% for Six**. They are immaterial to matched Bayes value but can affect outcomes under development-to-evaluation utility drift.

---

**Final reviewer judgment:** The strongest publishable theoretical contribution is the explicit connection between third-order utility curvature, transmitter switching geometry and finite-history information loss. Theorem 2 establishes conditional sensitivity identities, without proving a universal neural-architecture bifurcation. R60 should repair the proofs and bound that interpretation before submission. No new neural training is necessary to resolve these theoretical objections.