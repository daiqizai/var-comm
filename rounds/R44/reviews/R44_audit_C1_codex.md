# R44-C1 — Independent forensic scientific audit

## 1. Binding verdict

**`PASS_WITH_AMENDMENTS`**

The numerical results are reproducible. All **1,167 CSV data rows** passed independent recomputation or independent Monte Carlo replay, including the bootstrap confidence intervals.

However, the report contains several material scientific overstatements, an incorrect characterization of the `Six` peak, a latent development-set selection defect, and incomplete protocol and protection comparisons. **The claimed necessary-and-sufficient engineering boundaries are invalid as written.**

No realized development-selection confound was found that invalidates the published numerical tables.

I performed this audit using the specified frozen Python environment, single-threaded, without importing or executing `run_r44_c1.py`. No worktree files were modified.

---

## 2. Asset integrity and isolation

| Check | Result |
|---|---|
| R26 compressed input SHA-256 and byte count | PASS |
| R44 source SHA-256 | PASS |
| R44 `REPORT.md` SHA-256 | PASS |
| All six CSV SHA-256 hashes | PASS |
| `r44_summary.json` SHA-256 | PASS |
| Ledger coverage | 9/9 artifacts |
| Bootstrap draw SHA-256 | PASS |
| Duplicate R26 input keys | 0 |
| R26 input rows | 28,000 |
| Physical objects | 100 |
| Seeds | 2401–2405 |
| Historical holdout loading paths | 0 |
| ALOI-CONFIRM loading paths | 0 |

**Verified R26 input SHA-256**

```text
bdd95efb9f7502b8b136d3253262f9fd21ac6c0c7e2943b8f6a3910514b41495
```

**Verified bootstrap draw SHA-256**

```text
084076b498da5f28fcf5865559e88fc96cd9e09aaece11c54daefba98d95e87f
```

**Current R44 ledger SHA-256**

```text
8fd8310191deae15846adcfaf78a8f6b853bb8d6ee0e556b81842eabeb89ad9b
```

The R44 source reads the R26 development utility archive and its ledger. Static inspection supports the zero-holdout claim. Historical execution access cannot independently be established from source inspection alone.

**Reproducibility defect:** `run_r44_c1.py:1038–1052` regenerates a ledger that excludes `REPORT.md`, although the current ledger includes it. Executing the advertised reproduction command would remove report coverage from the ledger.

---

## 3. Recomputation parity

I independently reconstructed the stationary distributions using integer polynomial convolution and an exact multinomial equivalence-class enumeration for `Six`. I implemented the Markov DP backwards from the target state, using integer transition weights, and constructed the BSC channel using Kronecker products.

Bootstrap verification used PCG64, seed 2501, 10,000 paired resamples of 100 physical objects after seed pooling.

### Complete numerical parity table

| Artifact or quantity | Rows | Maximum absolute difference |
|---|---:|---:|
| State identification accuracy | 27 | `1.1102230246251565e-16` |
| State identification error | 27 | `1.1102230246251565e-16` |
| State class counts | 27 | `0` |
| Stationary `U_nat` | 604 | `2.220446049250313e-15` |
| Stationary `gain_over_static_nat` | 604 | `1.3183898417423734e-15` |
| Stationary gain CI endpoints | 604 | `1.052977149917922e-15` |
| Stationary `gain_over_static_norm` | 604 | `5.026361271642799e-16` |
| Stationary `diff_vs_full_nat` | 604 | `1.3149203947904198e-15` |
| Stationary difference CI endpoints | 604 | `9.792514021889076e-16` |
| Stationary `frac_of_full` | 604 | `4.480305015874819e-13` |
| Stationary `frac_of_oracle` | 604 | `2.3761548284539913e-13` |
| Stationary `breakeven_nat_per_fb_bit` | 604 | `4.926614671774132e-16` |
| Markov DP state accuracy | 256 | `6.661338147750939e-16` |
| Markov DP utility | 256 | `1.7763568394002505e-15` |
| Markov DP gain | 256 | `6.765421556309548e-16` |
| HMM same-seed independent replay, accuracy | 64 | `0` |
| HMM same-seed independent replay, utility | 64 | `2.220446049250313e-15` |
| HMM same-seed independent replay, gain | 64 | `6.088879400678593e-16` |
| Noisy feedback gain | 140 | `6.973588373426765e-16` |
| Noisy feedback CI endpoints | 140 | `4.926614671774132e-16` |
| Effective feedback error | 140 | `3.3306690738754696e-16` |
| Interleaving, all numeric fields | 36 | `1.7763568394002505e-15` |
| Equal-budget protection utility | 40 | `1.3322676295501878e-15` |
| Equal-budget protection differences | 40 | `1.4775507206632454e-15` |
| Equal-budget protection CI endpoints | 40 | `1.0477729794899915e-15` |
| Break-even \(\rho^*\) | 4 | `3.4416913763379853e-15` |

All categorical fields, policy identities, receiver selections, pair selections, bit counts and missing-value conventions matched.

The larger relative-fraction differences arise from floating-point cancellation in small gain denominators.

---

## 4. Stationary multinomial and theoretical audit

### 4.1 Sufficient-statistic algebra — PASS

For each block, let \(k=X_1+X_2+X_3\). Then

\[
\mathbf1_{\{k=1\}}
=\sum_iX_i-2\sum_{i<j}X_iX_j+3X_1X_2X_3,
\]

\[
\mathbf1_{\{k=2\}}
=\sum_{i<j}X_iX_j-3X_1X_2X_3.
\]

Subtracting and summing across blocks gives

\[
\boxed{
D=\sum_{t=1}^{H}
\left[
\sum_iX_{ti}
-3\sum_{i<j}X_{ti}X_{tj}
+6X_{t1}X_{t2}X_{t3}
\right].
}
\]

The identity holds for all eight masks. The report should explicitly include the history summation when defining \(D\).

The independently reconstructed weight distributions are

\[
P_L(k)=\frac{(11,3,9,9)}{32},\qquad
P_H(k)=\frac{(9,9,3,11)}{32}.
\]

Consequently,

\[
\boxed{\log\frac{P_H(\mathcal H)}{P_L(\mathcal H)}
=\ln(3)D+\ln(11/9)E}
\]

with

\[
\frac{\ln3}{\ln(11/9)}
=5.474702153884349.
\]

The stationary likelihood decomposition is correct.

### 4.2 Exact `Six` trajectory — MATERIAL CORRECTION

| \(H\) | `Six` | `E` | `D` | Full LLR |
|---:|---:|---:|---:|---:|
| 1 | 62.5000% | 53.1250% | 59.3750% | 62.5000% |
| 2 | 67.1875% | 54.2969% | 65.2344% | 67.1875% |
| 4 | 74.0356% | 56.1852% | 72.6067% | 74.3652% |
| 8 | 78.4056% | 58.7856% | 81.0697% | 82.5058% |
| 12 | 78.5463% | 60.7474% | 86.2130% | 87.4206% |
| 16 | 78.1697% | 62.3774% | 89.7083% | 90.7321% |
| 32 | **76.8938%** | 67.2592% | 96.4292% | 96.9521% |

All 27 published state-scaling rows reproduce.

However, the source explicitly skips `Six` at \(H=32\). My independent exact enumeration gives

\[
\boxed{A_{\rm Six}(32)=0.7689378405142422}
\]

with **8,656,417 reachable classes**.

The report's \(H=12\) peak claim is also overstated. I enumerated every integer history length from 1 through 16.

| \(H\) | Exact `Six` accuracy |
|---:|---:|
| 7 | 78.21579% |
| 8 | 78.40556% |
| **9** | **78.75934%** |
| 10 | 78.66000% |
| 11 | 78.73359% |
| 12 | 78.54628% |
| 13 | 78.53310% |
| 14 | 78.34504% |
| 15 | 78.32510% |
| 16 | 78.16965% |

**\(H=12\) is the maximum on the published sparse grid. \(H=9\) is the actual maximum over \(1\le H\le16\).**

Non-monotonicity is genuine.

### 4.3 Independent covariance and Gaussian limit — PASS WITH CORRECTION

The common mean is

\[
\mu=(1/2,1/2,1/2,3/8,3/8,3/8).
\]

Using the report's statistic ordering, I obtain

\[
64\Sigma_L=
\begin{pmatrix}
16&8&8&12&12&6\\
8&16&8&12&6&12\\
8&8&16&6&12&12\\
12&12&6&15&9&9\\
12&6&12&9&15&9\\
6&12&12&9&9&15
\end{pmatrix},
\]

\[
64\Sigma_H=
\begin{pmatrix}
16&8&8&12&12&10\\
8&16&8&12&10&12\\
8&8&16&10&12&12\\
12&12&10&15&13&13\\
12&10&12&13&15&13\\
10&12&12&13&13&15
\end{pmatrix}.
\]

Thus

\[
\max|\Sigma_L-\Sigma_H|=\frac1{16}.
\]

All twelve reported covariance eigenvalues match exactly.

I independently evaluated the Gaussian quadratic-discriminant probability through characteristic-function inversion.

| Quantity | Result |
|---|---:|
| Reported Monte Carlo estimate | 75.7763% |
| Independent same-seed replay | 75.7763% |
| Independent deterministic Gaussian integration | **75.7450386754%** |
| Estimated Monte Carlo SE | 0.04286 percentage points |
| Reported conservative SE bound | 0.05000 percentage points |

The reported estimate is statistically consistent with the deterministic result.

**Required theoretical amendment:** ordinary weak convergence under the CLT does not by itself establish convergence of Bayes classification accuracy. The missing argument can be supplied using a multivariate lattice local CLT. The six-dimensional support generates the full integer lattice, with a verified unit-determinant basis, and both covariance matrices are positive definite.

The asymptotic conclusion is defensible once that argument is included.

---

## 5. Stationary utility and bootstrap audit

All calibration-selected receiver masks and the `101` optimal pair reproduce. The calibration-static action also agrees with the development-best fixed action in all 64 tested operating configurations.

### Primary \(H=16\) results

| Level | Six gain | D gain | Full gain | D / Full | D − Full |
|---|---:|---:|---:|---:|---:|
| L1 | 0.019275 | 0.030516 | 0.031051 | 98.276% | −0.000535 |
| L2 | 0.015434 | 0.024205 | 0.024650 | 98.198% | −0.000444 |
| L3 | 0.006107 | 0.010504 | 0.010739 | 97.817% | −0.000234 |
| M1 | 0.001177 | 0.002474 | 0.002558 | 96.716% | −0.000084 |

All published stationary CIs reproduce.

Three reporting qualifications are necessary.

- **M1 remains inconclusive.** Its Full-versus-static CI is `[-0.0024182, +0.0075679]`. My additional paired D-versus-Six interval is `[-0.0005927, +0.0031953]`.
- **The one-bit action does not preserve Full state-identification accuracy at the transmitter.** Its noiseless utility is identical to Full because the receiver already computes the action. The best state-identification accuracies obtainable from that transmitted action alone are 90.395%, 90.682%, 90.104% and 87.271%, respectively. The reported 90.73% describes the receiver's underlying observation.
- **Feedback-bit accounting is encoding-dependent.** The 194,769 reachable `Six` classes at \(H=16\) require only 18 bits under enumerative encoding. The reported 25 bits correspond to packing the unconstrained six-count space. Full requires 9 sufficient-statistic bits, despite the `suff10b` label. The 48× efficiency comparison applies specifically to raw 48-bit feedback.

---

## 6. Markov drift and causal HMM

### 6.1 Exact DP and lag convention — PASS

All 16 scenarios, four levels and four deterministic policies reproduce to machine precision.

Both implementations correctly use the same timing convention:

\[
\boxed{\text{latest observation}=t-d-1,\qquad
\text{prediction lag}=d+1.}
\]

For the symmetric transition matrix,

\[
T^{d+1}
=\frac12
\begin{pmatrix}
1+a&1-a\\
1-a&1+a
\end{pmatrix},
\qquad a=(1-2p_{\rm sw})^{d+1}.
\]

Thus `delay=0` correctly represents one-step causal prediction.

The HMM implements the exact Bayesian forward recursion and propagates the posterior by

\[
P(e_t=H\mid\mathcal H)
=\frac12+(1-2p_{\rm sw})^{d+1}
\left(\pi_{t-d-1}-\frac12\right).
\]

No off-by-one error or future-observation leakage was found.

### 6.2 Independent HMM Monte Carlo audit

I additionally used independent PCG64 seed `906441`, 1,024 independent chains, 1,024 burn-in blocks and 4,096 evaluated blocks per chain, giving **4,194,304 evaluated predictions per nonzero-drift scenario**.

Monte Carlo SEs were estimated across independent chains to account for temporal correlation.

| \(p_{\rm sw},d\) | Published accuracy | Independent accuracy ± SE | Published L3 gain | Independent L3 gain ± SE |
|---|---:|---:|---:|---:|
| .01, 0 | 87.389% | 87.057% ± 0.059% | .009244 | .009145 ± .000024 |
| .02, 0 | 81.139% | 81.316% ± 0.058% | .006853 | .006904 ± .000023 |
| .05, 0 | 72.841% | 72.679% ± 0.050% | .003692 | .003737 ± .000018 |
| .10, 0 | 65.889% | 65.949% ± 0.040% | .001514 | .001584 ± .000012 |
| .20, 0 | 59.474% | 59.464% ± 0.030% | .000182 | .000191 ± .000005 |
| .05, 8 | 60.050% | 59.727% ± 0.063% | .000024 | .000012 ± .000003 |
| .10, 4 | 56.583% | 56.483% ± 0.045% | 0 | 0 |

Across all independently simulated scenarios and levels, the maximum standardized discrepancy was approximately **1.68 combined SE**, allowing for the original 200,000-step simulation's smaller sample size.

The HMM simulation passes.

### 6.3 Important limitations

- `Full_H16_aware` optimizes over the unordered \((D,E)\) summary. Under Markov drift, this statistic generally loses temporal-order information. It is not the unrestricted optimal ordered-history policy.
- At \(p_{\rm sw}=0\), the HMM row uses the analytical infinite-history limit.
- The reported HMM improvements are correctly rounded from 56.216% and 387.428%.
- At L3, \(p=.10,d=4\), the largest possible predicted posterior is \(0.66384\), below the calibration action threshold \(0.676521\). Zero adaptive gain is analytically justified.

**The claim that drift-aware policies completely prevent negative gains requires restriction to L3.**

Counterexamples already present in the CSV include:

| Level | \(p_{\rm sw}\) | \(d\) | Full aware gain | D aware gain |
|---|---:|---:|---:|---:|
| M1 | .02 | 8 | −0.000005058 | −0.000008442 |
| M1 | .05 | 2 | −0.000000414 | −0.000000156 |
| M1 | .10 | 0 | −0.000000027 | −0.000000029 |

These arise from calibration-to-development differences.

---

## 7. Noisy feedback

All 140 rows and bootstrap intervals reproduce.

The majority decoding probabilities are correct:

\[
q_3=3\varepsilon^2-2\varepsilon^3,
\qquad
q_5=10\varepsilon^3-15\varepsilon^4+6\varepsilon^5.
\]

The independent 33-by-64 offset-binary BSC matrix also agrees with

\[
T_{cy}=\varepsilon^{d_H(c,y)}
(1-\varepsilon)^{6-d_H(c,y)},\qquad c=D+16.
\]

All received words, including the 31 unused transmitted codewords, are correctly integrated into the Bayesian action rule.

### L3 Rep-5 claim

At \(\varepsilon=.20\),

\[
G_{\rm Rep5}=0.0086309307752,
\]

\[
\frac{G_{\rm Rep5}}{G_{\rm clean}}=80.3734\%.
\]

The reported 80.4% and CI `[+0.00134,+0.01605]` are correct.

However:

1. The Rep-5 schemes encode the **Full-derived action**. The recommended D-derived Rep-5 action was not evaluated in those rows. My independent D-derived calculation gives `0.00842368 nat` at L3 and 20% BER.
2. The dominance statement must be restricted to the evaluated grid and level. At M1 and 30% BER, both Rep-5 and six-bit D fall back to zero gain.
3. At L3 and 30% BER, my paired Rep-5-minus-D CI is `[-0.000169,+0.005263]`. Strict statistical superiority is unestablished there.
4. For the six-bit scheme, `eff_bit_err` represents **word error probability**, \(1-(1-\varepsilon)^6\). This field is mislabeled.
5. Majority-vote decoding discards vote-margin information. A transmitter using the entire received repetition word can sometimes improve utility.

### Missing protocol cost

Under noisy reverse feedback, the transmitter can execute an action different from the receiver's requested action. Correct receiver routing requires the actual primary/auxiliary packet identity to be observable.

The utility calculations implicitly assume this identity is available. The report needs to specify the packet labeling or synchronization mechanism and account for its cost.

---

## 8. Protection and interleaving stress tests

### 8.1 Published RS models — numerically correct

Under the equal-prior channel,

\[
P(|S|\ge2)=\frac12,\qquad
P(S\ne\emptyset)=\frac{11}{16}.
\]

Therefore the tested systematic RS(3,2) utility is

\[
U_{32}=\frac12u_{101}
+\frac1{16}(u_{001}+u_{100}),
\]

and RS(3,1) utility is

\[
U_{31}=\frac{11}{16}u_{111}^{\rm compressed}.
\]

All protection results and paired intervals reproduce.

**RS(3,1) is tested only on the three-primary-view action.** It already beats uncoded Full at L2–M1, with positive paired confidence intervals in both budget groups.

### 8.2 Can cooperative codes also carry B?

Yes, when the representation and packet allocation permit it.

The tested full-precision RS(3,2) payload already consumes the available capacity. Adding an independent full-size B packet while retaining its existing protection requires additional capacity or compression.

The report does not exhaust the equal-budget alternatives.

For example, within the **24,576-bit packet budget**, three R26 INT8 descriptors occupy only 18,432 bits. A cooperative transmitter could replicate a compressed joint `AAB` payload and use the existing INT8 receiver utilities. Under the report's additive utility assumptions, its expected utility is

\[
U_{31,\mathrm{AAB}}
=\frac{11}{16}\left(u^{I8}_{101}
+w u^{I8}_{010}\right).
\]

My independent analytical stress test gives:

| Level | Replicated INT8 AAB utility | Gain over FP32 Full |
|---|---:|---:|
| L1 | 3.07513 | +0.38720 |
| L2 | 2.77931 | +0.37776 |
| L3 | 1.88099 | +0.31194 |
| M1 | 0.94826 | +0.14486 |

These are counterfactual expected utilities using R26 measurements. They are not serialized end-to-end measurements of this additional protocol.

At L3, this alternative even exceeds the published independent-interleaving point estimate by `0.01488 nat`, although the paired interval crosses zero.

An analogous compressed systematic RS(3,2) design carrying B in the parity packet's remaining capacity gives positive point differences from FP32 Full of `+0.00192`, `+0.01175`, `+0.03737`, and `+0.00647 nat`, assuming the necessary packet assembly is available.

Consequently, the published RS(3,2) deficit describes one particular payload allocation. It cannot establish a general limitation of two-camera protection.

### 8.3 Interleaving mixture — mathematically valid, physically conditional

The proposed mixture

\[
P_\rho=(1-\rho)\operatorname{Ber}(0.5)^3+\rho P_e
\]

is a valid probability distribution for \(0\le\rho\le1\).

It preserves

\[
P_\rho(X_i=1)=\frac12
\]

and gives

\[
P_\rho(000)=\frac18+\frac{3\rho}{16}.
\]

The corresponding pairwise Pearson correlation is

\[
\operatorname{Corr}(X_i,X_j)=\frac{\rho}{2}.
\]

Thus \(\rho\) is a mixture weight. It is not directly the measured temporal correlation coefficient.

The model also lacks a derivation from a joint temporal packet-erasure process. Under the earlier Markov model with conditionally independent block emissions and identical single-packet marginals, selecting one packet from each distinct block already yields independent packet outcomes. Additional temporal dependence requires a separate model.

### 8.4 Break-even thresholds — PASS

I independently solved the affine utility crossings and checked that the calibration-selected action is actually active at each root.

| Level | Exact recomputed \(\rho^*\) | Active action |
|---|---:|---|
| L1 | 0.9261114798098774 | AAB |
| L2 | 0.9567692742666011 | AAA |
| L3 | 0.9434028068333430 | AAB |
| M1 | 0.9833899559195144 | AAA |

All four reported values are correct within rounding.

These are conditional break-even points for the specified mixture and estimated utilities. They are not universal physical coherence thresholds.

### 8.5 Development-selection defect — CONFIRMED

`run_r44_c1.py:939` uses

```python
max(u_aaa_indep, u_aab_indep)
```

for the interleaving point estimate.

Lines 945–947 use calibration selection for its bootstrap CI.

This is an inconsistent estimator definition.

| Level | Cal AAA − AAB | Dev AAA − AAB | Realized disagreement |
|---|---:|---:|---|
| L1 | +0.229435 | +0.230010 | No |
| L2 | +0.241375 | +0.242661 | No |
| L3 | +0.118404 | +0.118062 | No |
| M1 | +0.072592 | +0.072920 | No |

Both procedures select AAA in all four cases.

**Realized numerical impact: zero. Mandatory source correction: yes.**

The break-even implementation at lines 877–881 similarly calculates the development upper envelope without explicitly enforcing calibration-action eligibility. The four current roots survive the stricter independent check.

---

## 9. Line-by-line `REPORT.md` audit

I mechanically checked all **70 displayed table rows**, including their reported percentages, utilities, confidence endpoints and cost fields. No numerical transcription or rounding errors were found under the implemented definitions.

The following amendments remain mandatory.

| Report lines | Finding | Required amendment |
|---|---|---|
| 1, 16–20 | “Real protocol” and equal-latency language exceed the experiment | Describe analytical protocol modeling and unequal one-block versus three-block latency. |
| 4 | Data and bootstrap specifications verified | Specify that inference is conditional on frozen selection and fitted receivers. |
| 5 | Runtime values match the summary | Historical wall time, CPU time and memory are self-reported measurements, independently unverified. |
| 6–10 | Reproduction command regenerates an incomplete ledger | Include the report in ledger regeneration or document separate finalization. |
| 28–32 | Algebra and numerical weights correct | Include the history summation explicitly. |
| 38–43 | All finite-grid values correct | Restrict the peak description to the sampled grid. |
| 44 | \(H=32\) `Six` uses an asymptotic estimate | Replace with actual `76.8938%`, 8,656,417 classes. |
| 47–49 | Covariance result correct, asymptotic proof incomplete | Add the lattice local-CLT justification, correct the peak and distinguish the deterministic limit from MC. |
| 50 | D accuracy and exponential consistency correct | State the stationary IID assumption. |
| 56–79 | All stationary numbers and CIs verified | Clarify encoding conventions, action information and Oracle construction. |
| 69 | `−0.00000` obscures the negative CI endpoint | Report the actual upper endpoint `−2.42553e−6`. |
| 81 | Ratios correct, broad superiority language excessive | Disclose M1 uncertainty and the raw-feedback basis of 48×. |
| 89–108 | All reported DP and HMM estimates verified | Distinguish exact DP, finite MC, and the analytical zero-switch HMM limit. |
| 111 | Negative blind gains verified on the L3 grid | Restrict the assertion to evaluated scenarios or supply a general proof. |
| 112 | L3 maximum gap is `0.000258009 nat` | Restrict to L3 and disclose negative M1 counterexamples. |
| 113 | 56% and 387% calculations correct | The Bayesian filter uses nonlinear posterior updates. A fixed exponentially weighted observation rule is a different algorithm. |
| 119–124 | All displayed noisy-feedback numbers and intervals verified | Include or explicitly acknowledge the omitted 15% BER rows. |
| 126 | 80.4% and CI correct | Restrict dominance to evaluated scenarios and disclose the Full-derived action. |
| 136–156 | All displayed protection values verified | Identify the tested RS payload allocations and acknowledge untested auxiliary alternatives. |
| 158 | Gallery size and `<0.001 nat` statement verified | Clarify shared gallery assumptions, routing metadata, cooperation traffic and packet labels. |
| 162 | Outage reduction correct | Exact utility ratios are 19.94×, 22.13×, 27.66× and 59.20×. Describe the mixture as a sensitivity model. |
| 164–167 | All break-even values verified | Qualify them as conditional point estimates. |
| 171–178 | Necessary-and-sufficient engineering conclusion unsupported | Replace with empirical operating-region findings. |

---

## 10. Decisive falsification of the final engineering claim

The strongest problem is the conclusion in lines 171–178.

The report separately evaluates drift, delay and feedback noise. Its final conclusion combines them into a claimed sufficient operating region without evaluating their interaction.

I independently composed the drift-aware DP with the report's feedback channel and transmitter decision rule.

For L3, \(w=.23\), \(p_{\rm sw}=.05\), and \(\varepsilon_{\rm fb}=.20\):

| Delay | Statistic | 1-bit gain | Rep-3 gain | Rep-5 gain |
|---:|---|---:|---:|---:|
| 0 | Full | 0 | 0.000321 | 0.001226 |
| 0 | D | 0 | 0.000208 | 0.001100 |
| 2 | Full | 0 | 0 | 0.000176 |
| 2 | D | 0 | 0 | **0** |
| 4 | Full | 0 | 0 | **0** |
| 4 | D | 0 | 0 | **0** |

Even at zero additional delay, the unprotected action feedback falls back to the static policy.

These are direct counterexamples to the asserted sufficiency of the stated conditions.

Furthermore, the published gains are **gross expected utility differences**. Strictly positive net utility requires explicit charges for reverse signaling, latency, cooperation, metadata amortization and any necessary packet identification.

The experiment supplies some break-even quantities but does not establish a complete net-utility objective.

---

## Final disposition

| Audit dimension | Verdict |
|---|---|
| Asset integrity and isolation | PASS |
| Stationary mathematics | PASS |
| Published numerical CSV tables | PASS |
| Bootstrap recomputation | PASS |
| Markov causality and DP | PASS |
| Independent HMM simulation | PASS |
| Noisy feedback implementation | PASS |
| Gaussian asymptotic interpretation | AMEND |
| Development-selection consistency | AMEND |
| Protection and interleaving generalization | AMEND |
| Necessary-and-sufficient engineering conclusion | REJECT |

**Binding verdict remains `PASS_WITH_AMENDMENTS`.**

The core finite-history numerical evidence is credible. The `Six` peak, Gaussian-limit presentation, calibration-selection inconsistency, protocol observability assumptions and universal engineering claims must be corrected before scientific acceptance.