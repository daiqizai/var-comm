=== [agy-codex Summary] ===
exit_code  : 0
session_id : 01a2c36d-8999-7c52-b7a4-3e2bbbd78276
workdir    : <WORKTREE>
sandbox    : read-only
result_md  : <ISOLATED_HOME>/tmp/agy-codex-runs/20261230-041103-39323/result.md
full_log   : <ISOLATED_HOME>/tmp/agy-codex-runs/20261230-041103-39323/exec.log
=== [Codex Result] ===
# R53-C1 independent forensic audit

## Binding verdict — `INVALID_BUG_FOUND`

**R53-C1 fails mathematical acceptance because its central finite-horizon gain theorem contains a factor-of-two error.** The error propagates into all ten `oracle_mid_gain_nat` entries in the theorem geometry CSV.

The independently reconstructed out-of-fold results, exact channel TV curves, feedback evaluations and operating-weight grid remain numerically reproducible. A second, smaller implementation defect affects the Markov sliding-window comparator.

| Audit component | Disposition |
|---|---|
| Holdout isolation and input provenance | PASS |
| Switching roots, width, midpoint and derivatives | PASS |
| Centered action differences | PASS |
| Finite-horizon utility-gain theorem | **FAIL — P0** |
| Geometry CSV oracle gains | **FAIL — P0** |
| Exact TV and sufficient-statistic calculations | PASS |
| Horizon, paired contrasts and BSC tables | PASS |
| Causal HMM filtering | PASS |
| Markov sliding-window Full comparator | **FAIL — P1** |
| Exact bisect solver | PASS |
| QualityGate `0/97` against BestFixedEval | PASS |
| Generalized QualityGate annihilation claim | **FAIL — overstatement** |

**Audit resource consumption:** `0.0` GPU-min. All calculations used the requested frozen Python environment with `-I -B`, the specified NumPy overlay, and GPU visibility disabled. No repository files were modified.

---

## 1. Holdout isolation and provenance

I inspected `run_r53_c1.py`, its imported `exact_policy_core_v2.py`, and the upstream R52 utility construction and fold assignment.

The R53 runner has a single experimental data input.

```text
experiments/R52-C1_unbounded_beta_score_forensics/
r52_c1_beta_sweep_utilities.npz
```

**Independently computed SHA-256**

```text
eb75725de46b117b880203c015a3c8842371c014da8b90cfdbfd8559125b05b1
```

This exactly matches `r53_c1_summary.json`.

I additionally verified:

- All 20 selected `bcap5000` arrays have the expected binary64 types and shapes.
- All zero-mask utilities are exactly zero.
- All selected values are finite.
- All 120 fitted temperatures are interior, with maximum fitted β of approximately `244.43043`.
- The 25-object contiguous evaluation slices agree with R51/R52's rotating disjoint folds.
- All 80 calibration/evaluation fold geometry comparisons agree with the upstream R52 summary.
- The regenerated 20,000-draw bootstrap index hash matches the recorded hash.

No access path to ALOI-CONFIRM, COCO confirmation data or historical locked holdouts was identified in the audited runner or its policy dependency. This audit accessed none of them.

The historical execution's complete filesystem access cannot be independently established without a contemporaneous access trace. The source and input lineage support the isolation claim.

**Minor correction:** The runner's docstring claims that `CUDA_VISIBLE_DEVICES=""` is enforced. The script itself does not set it. Its computation is nevertheless CPU-only.

---

## 2. Independent mathematical verification

### 2.1 Switching geometry — PASS

Write

\[
a=u_{\rm aux},\qquad b=\bar\Delta_2,\qquad c=\Delta_3.
\]

For the AAA-minus-AAB action difference, direct summation over the eight masks gives

\[
\Delta_E(w)=\frac{a+6b+9c-16aw}{32},
\]

\[
\Delta_O(w)=\frac{3a+2b+11c-16aw}{32}.
\]

Consequently,

\[
K=a-2b+c,\qquad
\Delta_O-\Delta_E=\frac K{16}.
\]

The two roots are

\[
w_E=\frac{a+6b+9c}{16a},\qquad
w_O=\frac{3a+2b+11c}{16a}.
\]

Their signed width and midpoint are

\[
W=\frac{K}{8a},\qquad
w_{\rm mid}=\frac{a+2b+5c}{8a}.
\]

At the midpoint,

\[
\boxed{\Delta_O=-\Delta_E=K/32.}
\]

These identities require no view symmetry for the stated channel laws and normalized utility convention.

All **231 valid cases matched exactly using rational arithmetic**. All nine rejected cases were confirmed as VGGT evaluation fold 1 for FA and both QualityGate variants, across the three pairs.

Three valid cases have negative \(K\), all belonging to VGGT QualityGate 3Way calibration fold 0. Orientation reversal is therefore empirically relevant.

### 2.2 Central finite-horizon theorem — P0 failure

[REPORT.md, lines 16–17](experiments/R53-C1_bifurcation_theory_horizon_synthesis/REPORT.md#L16) states

\[
U_{\mathcal S}-U_{\rm Static}
=\frac{|K|}{32}\operatorname{TV}(P_E,P_O).
\]

**This is incorrect under the runner's equal-prior expected-utility convention.**

Let \(A\) denote the summaries for which the policy selects AAA. Taking AAB as the static reference at the midpoint gives

\[
\begin{aligned}
G_{\mathcal S}
&=\frac12\left[
P_E(A)\Delta_E+P_O(A)\Delta_O
\right]\\
&=\frac{K}{64}\left[P_O(A)-P_E(A)\right].
\end{aligned}
\]

Optimizing the decision region yields the corrected identity

\[
\boxed{
G_{\mathcal S}^{*}(H)
=\frac{|K|}{64}
\operatorname{TV}\!\left(
P_{E,\mathcal S}^{(H)},P_{O,\mathcal S}^{(H)}
\right).
}
\]

In particular,

\[
\boxed{G_{\rm Oracle}^{*}=|K|/64.}
\]

The missing factor is the environment prior \(1/2\).

An elementary counterexample takes \(u_0=0\) and every nonempty utility equal to one. Then \(K=1\), \(w_{\rm mid}=1/8\), static utility is \(22/32\), and oracle utility is \(45/64\). The gain is \(1/64\).

I independently tested all 231 valid cases against 37 channel/statistic settings per case.

| Identity | Exact matches |
|---|---:|
| Published \(|K|\mathrm{TV}/32\) | **0 / 8,547** |
| Corrected \(|K|\mathrm{TV}/64\) | **8,547 / 8,547** |

The runner's original verification checks the action-difference identity, but never verifies the resulting expected-utility gain identity.

### 2.3 Geometry CSV correction

[run_r53_c1.py, line 460](experiments/R53-C1_bifurcation_theory_horizon_synthesis/run_r53_c1.py#L460) must use

```python
oracle_mid_gain_nat = float(abs(th110["K"]) / 64)
```

The independently verified replacements are:

| Receiver | Published | Correct |
|---|---:|---:|
| DINO FA | 0.020171780 | 0.010085890 |
| DINO QG 3Way | 0.009362663 | 0.004681331 |
| DINO QG COIL | 0.012042824 | 0.006021412 |
| DINO LA 3Way | 0.024443761 | 0.012221880 |
| DINO LA COIL | 0.023282149 | 0.011641075 |
| VGGT FA | 0.005168105 | 0.002584053 |
| VGGT QG 3Way | 0.002076352 | 0.001038176 |
| VGGT QG COIL | 0.002559302 | 0.001279651 |
| VGGT LA 3Way | 0.038776056 | 0.019388028 |
| VGGT LA COIL | 0.024522477 | 0.012261238 |

The maximum scientific discrepancy is **`0.01938802824683651` nat**.

The separately calculated out-of-fold Oracle rows already incorporate the correct equal-prior averaging. They should remain unchanged.

### 2.4 Partial derivatives — PASS with qualifications

Independent differentiation gives

\[
\nabla_{(a,b,c)} W=
\left(
\frac{2b-c}{8a^2},
-\frac1{4a},
\frac1{8a}
\right),
\]

\[
\nabla_{(a,b,c)} w_{\rm mid}=
\left(
-\frac{2b+5c}{8a^2},
\frac1{4a},
\frac5{8a}
\right).
\]

All six formulas are correct.

The following qualifications are mandatory:

- \(u_0=0\) is explicitly stated in the report and holds throughout the input archive. It is essential for the runner's current additive AAB formulation.
- \(K>0\) describes positive signed switching width. It is not equivalent to submodularity.
- For \(b,c\ge0\), the midpoint derivative with respect to \(a\) is nonpositive. Strict negativity additionally requires \(2b+5c>0\).
- With \(a\) fixed, \(\delta c<2\delta b\) guarantees a decrease in signed \(K\) and \(W\). Increasing the midpoint separately requires \(2\delta b+5\delta c>0\).
- Shrinking absolute width or absolute oracle gain requires control of the sign crossing of \(K\).
- Proportional scaling is an exact mathematical special case. The measured LearnedAttn utility changes are not exactly proportional.

### 2.5 Iso-\(u_3\) corollary — missing assumption

The report's symmetric-singleton condition is insufficient.

With symmetric singleton utility \(a\),

\[
b=\frac{u_{s_1\cup m_b}+u_{s_2\cup m_b}}2-a,
\qquad
c=u_{111}-u_{m_p}.
\]

Therefore \(u_{111}=a+b+c\) additionally requires

\[
\boxed{
u_{m_p}
=\frac{u_{s_1\cup m_b}+u_{s_2\cup m_b}}2.
}
\]

Full pair symmetry is sufficient.

The archived pooled receivers violate the required identity by amounts reaching **`0.0091010674` nat**.

Under the additional identity, fixed \(U=u_{111}\), and fixed \(c\), the reported derivatives are algebraically correct:

\[
K'=3,\qquad
W'=\frac{2U-3c}{8a^2},\qquad
w_{\rm mid}'=-\frac{2U+3c}{8a^2}.
\]

Their strict signs require the corresponding numerator inequalities. The corollary must be presented as a constrained special case.

There is also a minor implementation-domain inconsistency. The local theorem helper rejects \(a\le10^{-12}\), while the reference rejects \(a/2\le10^{-12}\). I reproduced a disagreement at \(a=1.5\times10^{-12}\). No archived case is affected.

---

## 3. Exact independent numerical recomputation

I reconstructed the channel distributions through integer dynamic programming, independently derived the action gaps, regenerated the paired bootstrap samples, and independently accumulated policy action probabilities.

### 3.1 Complete table reconciliation

| CSV | Rows | Numerical cells | Replay `max_abs_err` |
|---|---:|---:|---:|
| `theorem_geometry` | 10 | 170 | 0.0 |
| `exact_tv_horizons` | 10 | 134 | 0.0 |
| `horizon_rx_synthesis` | 110 | 2,320 | 0.0 |
| `paired_horizon_contrasts` | 30 | 330 | 0.0 |
| `bsc_feedback` | 50 | 450 | 0.0 |
| `markov_hmm` | 30 | 330 | 0.0 |
| `w_phase_diagram` | 970 | 15,520 | 0.0 |
| **Total** | **1,210** | **19,254** | **0.0** |

**Deterministic replay:** `18,924/18,924` numerical cells reproduced with `max_abs_err = 0.0`.

**Independent mathematical correctness:** `max_abs_err = 0.01938802824683651` across the deterministic tables, entirely attributable to the erroneous oracle-gain column.

All labels, missing fields, positivity flags and row ordering also agree.

### 3.2 Full sufficiency and exact TV

The full-history likelihood ratio is

\[
\frac{P_O(h)}{P_E(h)}
=\left(\frac{11}{9}\right)^{N_3-N_0}
3^{N_1-N_2}.
\]

Consequently, \((N_3-N_0,N_1-N_2)\) is genuinely lossless for binary environment inference under these fixed-environment, conditionally IID laws.

I verified equality of the complete probability-bucket multisets against the eight-mask implementation for all six tested horizons through 16.

The reported Full, D, E, Six TV values, state counts, costs and retention ratios reproduce exactly.

**Six peak correction:** The published six-point grid has its maximum at \(H=12\), but the integer-horizon local-peak claim fails.

| H | Exact Six TV |
|---:|---:|
| 8 | 0.568111217 |
| **9** | **0.575186802** |
| 10 | 0.573199977 |
| 11 | 0.574671728 |
| 12 | 0.570925590 |
| 13 | 0.570662040 |
| 16 | 0.563393056 |

The highest value among integers 1–16 occurs at **H=9**. A saturation or asymptotic claim is unsupported by the reported Six horizons.

D/Full retention increases monotonically over the independently checked integers 1–64. The report's `99.75%` retention at 64 is correct.

The original research-design prediction of greater than 96% D retention throughout \(H\ge4\) fails at 4 and 8. Its E-retention prediction below 30% fails by 16.

### 3.3 Exact bisect solver

I tested the actual fast-solver functions against independent brute-force integer cross-multiplication.

| Check | Result |
|---|---:|
| Receivers × weights × folds × statistics | 11,640 |
| Additional boundary, reversed-orientation and tie checks | 102 |
| Rational discrepancies | **0** |
| Maximum action-rate error | **0** |

The \(O(\log N)\) lookup claim is valid following preprocessing, with \(N\) representing the distinct sorted likelihood-ratio buckets.

---

## 4. Markov HMM and Monte Carlo audit

### 4.1 Causal filtering — PASS

An independent predictive-odds implementation reproduced every stored HMM conditional action rate exactly.

The filter selects the action using the previous observations, consumes the current observation, and then applies the Markov transition. I found no current-observation leakage.

The six evaluated receivers have positive calibration-\(K\) orientation in every fold.

### 4.2 Independent Monte Carlo variance

I ran **64 additional independent 200,000-step trajectories per switching probability**, each with 5,000 burn-in steps. This provides 64 million additional retained simulation steps.

| \(\rho\) | Recorded HMM \(r_O-r_E\) | Replicate mean | Single-run SD | Variance |
|---:|---:|---:|---:|---:|
| .99 | .743157 | .739513 | .004911 | 2.412e−5 |
| .98 | .635852 | .624942 | .005009 | 2.509e−5 |
| .95 | .446942 | .452428 | .004742 | 2.249e−5 |
| .90 | .321120 | .319127 | .003632 | 1.319e−5 |
| .80 | .190808 | .188781 | .002822 | 7.961e−6 |

The largest standardized deviation is approximately `2.18 SD` at \(\rho=.98\). These results are compatible with finite-trajectory variation.

At \(\rho=.95\), the single-run gain SD is approximately `0.0000547` nat for DINO LA COIL and `0.0000576` for VGGT LA COIL. The object-bootstrap uncertainty is considerably larger.

The reported bootstrap intervals condition on the realized channel action rates. They do not incorporate trajectory uncertainty.

### 4.3 Sliding-window tie defect — P1

[run_r53_c1.py, lines 353–374](experiments/R53-C1_bifurcation_theory_horizon_synthesis/run_r53_c1.py#L353) computes window likelihoods by subtracting floating-point cumulative log-likelihood sums.

Exact zero-likelihood ties can acquire a small negative value.

| \(\rho\) | Exact ties | Incorrect tie actions |
|---:|---:|---:|
| .99 | 3,764 | 8 |
| .98 | 4,049 | 24 |
| .95 | 5,135 | 75 |
| .90 | 5,975 | 38 |
| .80 | 7,221 | 48 |
| **Total** | **26,144** | **193** |

Recomputing the original trajectories using exact integer likelihood comparisons changes:

- All 30 `win16_full_minus_static` means.
- All 60 corresponding CI endpoints.
- Maximum mean discrepancy of `3.63066759e-06` nat.
- Maximum CSV discrepancy of **`1.0546418453348527e-05` nat**.
- Zero CI positivity classifications.

Use integer \((E,D)\) window counts with exact likelihood comparisons. All non-tie decisions matched.

The causal HMM and D-window results are unaffected.

I also independently computed the exact stationary Markov window-distribution performance by dynamic programming. At \(\rho=.95\), the population Full-window action-rate difference is `0.37773058`, compared with the recorded single-trajectory `0.36938646`.

The sliding-window classifier uses a fixed-environment likelihood rule under switching. Its action-rate difference should be described as an achieved discrimination quantity. It is not generally the full Markov-history TV.

---

## 5. Hostile QualityGate stress-test

### 5.1 The narrow `0/97` result is genuine

Every reported receiver-weight combination was independently recomputed.

| QualityGate receiver | Full−BestFixedEval CI+ | Full−Static(cal) CI+ | Full−pooled BestFixedCal CI+ | D−Six CI+ |
|---|---:|---:|---:|---:|
| DINO 3Way | **0/97** | **3/97** | 0/97 | 9/97 |
| DINO COIL | **0/97** | **7/97** | 0/97 | 9/97 |
| VGGT 3Way | **0/97** | **2/97** | 0/97 | 5/97 |
| VGGT COIL | **0/97** | **6/97** | 0/97 | 5/97 |

Here, Static(cal) selects its fixed action separately within each calibration fold. The pooled BestFixedCal diagnostic chooses one common action from the pooled calibration utilities.

The latter is a diagnostic because pooling the rotating calibration folds reuses objects across evaluation roles.

I additionally partitioned the continuous weight range at every Full-policy switching event, covering **4,343 affine segments** across the four receivers. A bootstrap endpoint upper-bound check found no intervening CI-positive Full−BestFixedEval region.

The `0/97` finding is consequently robust to grid refinement for this archived experiment.

### 5.2 The broader annihilation claim fails

The following fold-calibrated Static comparisons are CI-positive:

| Receiver | Positive grid weights |
|---|---|
| DINO 3Way | .460–.470 |
| DINO COIL | .265–.290 and .380 |
| VGGT 3Way | .320–.325 |
| VGGT COIL | .260–.285 |

For example, DINO QualityGate COIL at \(w=.380\) achieves

\[
+0.0100081\ [0.0012598,\ 0.0198375]\ {\rm nat}
\]

against fold-calibrated Static.

The same receiver has zero positive intervals against BestFixedEval.

Several positive Static comparisons are driven by one active fold. They warrant exploratory interpretation.

### 5.3 Midpoint mismatch and object variance both matter

| Receiver | Calibration midpoint SD¹ | Pooled eval half-width | Cal mids inside eval bands |
|---|---:|---:|---:|
| DINO QG 3Way | .06866 | .02351 | 0/4 |
| DINO QG COIL | .04768 | .03024 | 1/4 |
| VGGT QG 3Way | .12571 | .02433 | 1/3 valid |
| VGGT QG COIL | .08780 | .02998 | 1/3 valid |

¹ Population SD across four observed calibration midpoints.

These measurements support substantial midpoint mismatch. The two VGGT variants each additionally have one invalid evaluation-fold interval.

However, even granting an oracle common evaluation midpoint and matching the policy to the pooled evaluation utility leaves substantial uncertainty.

| Receiver | Matched H16 gain | Conditional 95% object CI |
|---|---:|---:|
| DINO QG 3Way | +.003814 | [−.011309, .019172] |
| DINO QG COIL | +.004905 | [−.008402, .018059] |
| VGGT QG 3Way | +.000846 | [−.007309, .008401] |
| VGGT QG COIL | +.001042 | [−.005717, .007307] |

These are deliberately optimistic, evaluation-informed diagnostics.

At the original fold calibration midpoints, within-fold object variation accounts for approximately **90.4%–94.6%** of observed Full−Static variance.

The evidence supports three distinct effects:

1. Calibration mismatch suppresses the fixed-weight point estimates.
2. Object heterogeneity makes the remaining gains difficult to distinguish at \(N=100\).
3. The retrospective pooled comparator materially changes the conclusion.

No single-factor causal explanation is justified.

### 5.4 Direct information-value diagnostic

I retained each fold's original Full policy and compared it with an environment-independent randomized action having the same marginal AAA frequency. This removes the effect of changing the overall action mix.

| Receiver | H16 information gain | Conditional 95% CI |
|---|---:|---:|
| DINO QG 3Way | +.003814 | **[.001613, .006055]** |
| DINO QG COIL | +.004905 | **[.002558, .007270]** |
| VGGT QG 3Way | +.000534 | [−.000733, .001741] |
| VGGT QG COIL | +.001042 | [−.000282, .002293] |

Both DINO QualityGate variants retain detectable environment-dependent information value under this diagnostic.

**The claim that QualityGate completely eliminates higher-order adaptation must be withdrawn.**

### 5.5 Further robustness checks

- All four QualityGate receivers remain `0/97` against BestFixedEval at \(H=64\).
- All four remain `0/97` when BestFixedEval is reselected inside each bootstrap draw.
- VGGT QG 3Way has five positive Full−BestFixedEval point estimates at \(H=16\), with maximum `+0.00018430` at \(w=.415\). Their CIs cross zero.

---

## 6. Feedback-cost interpretation

The numerical cost calculations reproduce exactly:

\[
c_{\rm fb}^*=\frac{1000G}{B}
\quad\text{mnat per feedback bit}.
\]

They assume one feedback message per action decision and a linear bit charge.

At \(H=16\):

| Receiver | RX action, 1 bit | D count, 6 bits | Full statistic, 9 bits |
|---|---:|---:|---:|
| DINO LA COIL | 10.3861 | 1.6824 | 1.1540 |
| VGGT LA COIL | 11.3158 | 1.8311 | 1.2573 |

The report must explicitly distinguish the deployment requirements:

- **One-bit RX decision:** RX needs the history statistic, policy orientation, operating weight or equivalent calibrated decision threshold, and synchronized action mapping.
- **D-count feedback:** RX sends the integer statistic. TX performs the calibrated policy lookup.
- **Full-statistic feedback:** RX sends an index identifying the sufficient-statistic state. TX performs the lookup.

The bit counts represent fixed-length statistic representations. They exclude protection, synchronization, latency, threshold distribution and implementation overhead.

The BSC experiment corrupts a **one-bit action decision**, including the D-based action. It does not simulate a noisy six-bit D-count message.

The runner's comment claiming \(r_E+r_O=1\) at the midpoint is also incorrect under deterministic AAA-on-tie handling. At \(H=16\), Full has \(r_E+r_O=1.01695064\). The implemented direct BSC evaluation remains correct.

---

## 7. Mandatory amendments for `AUDIT_AMENDMENT.md`

The following dispositions are required before renewed acceptance.

| ID | Required amendment |
|---|---|
| **P0-01** | Correct the finite-horizon and Oracle expected-gain laws to \(|K|\mathrm{TV}/64\) and \(|K|/64\). Preserve the action-difference identity \(K/32\). |
| **P0-02** | Correct all ten `oracle_mid_gain_nat` cells. Add independent expected-utility assertions covering the gain law, including a nonempty-mask unit-utility counterexample. |
| **P1-01** | Replace cumulative floating LLR tie decisions with exact integer comparisons. Regenerate the affected Markov Full-window fields and summary rates. |
| **P1-02** | State the iso-\(u_3\) pair-utility constraint, derivative sign conditions, compression conditions and normalized utility assumption. Harmonize validity tolerances. |
| **P1-03** | Restrict the QualityGate conclusion to absence of CI-positive Full−BestFixedEval under the specified protocol. Include the Static(cal), oracle-weight and variance stress-tests. |
| **P1-04** | Correct the Six peak to the sampled-grid maximum at 12 and the integer 1–16 maximum at 9. Withdraw unsupported saturation language. |
| **P1-05** | Document conditional pointwise bootstrap inference, fitted-policy conditioning, retrospective comparator selection and absence of simultaneous multiplicity control. |
| **P1-06** | Document feedback knowledge, lookup location, message representation and BSC scope. |
| **P1-07** | Distinguish exact channel arithmetic, binary64 utility evaluation, bootstrap sampling and finite-trajectory Monte Carlo estimation. |
| **P1-08** | Explicitly record the failed D/E retention predictions and qualify architecture-level causal interpretations. |

### Additional numerical corrections to `REPORT.md`

| Location | Published claim | Verified correction |
|---|---|---|
| Line 54 | DINO QG COIL BSC `+.00303` | `+.00295` |
| Line 56 | VGGT FA BSC `+.00124` | `+.00130` |
| Line 70 | QG COIL range −.00035 to −.00544 | Actual combined range **−.0062767 to −.0002132** over .310–.370 |
| Line 72 | FA/LA peak range +.00791 to +.01529 | **+.00206386 to +.01528910**, including VGGT FA |
| Line 73 | Continuous QG COIL D−Six intervals | DINO has 9 positive grid points in three separated runs. VGGT has 5 in three separated runs. |
| Line 79 | Seeds 5301–5306 as simulated trajectories | Five stochastic trajectories use 5302–5306. The \(\rho=1\) entry is an analytical Oracle shortcut. |

The reported VGGT LA COIL versus QG COIL paired Full−Static positives and the corresponding DINO inconclusive contrasts reproduce correctly. Those comparisons use receiver-specific calibration midpoints. They do not establish a common-weight causal architecture effect.

The D−Six positive grid sets for the two COIL receiver paradigms are indeed disjoint on both backbones. Their disjointness establishes a descriptive difference in these evaluated operating regions.

---

## Final disposition

**`INVALID_BUG_FOUND` — binding.**

Preserve the original artifacts as forensic evidence. Correct the theorem, ten oracle-gain cells and Markov window tie implementation in a versioned remediation, then repeat the independent verification before accepting R53-C1.

The audited out-of-fold horizon results, paired contrasts, BSC evaluations, exact TV calculations, bisect solver and narrow QualityGate `0/97` finding remain reusable.

**Holdouts remain sealed. GPU consumption was `0.0` GPU-min. No repository files were changed.**
