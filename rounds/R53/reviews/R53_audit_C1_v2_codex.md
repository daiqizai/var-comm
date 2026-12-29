=== [agy-codex Summary] ===
exit_code  : 0
session_id : 01a2c37f-c1af-7602-a863-50460b9b01c3
workdir    : <WORKTREE>
sandbox    : read-only
result_md  : <ISOLATED_HOME>/tmp/agy-codex-runs/20261230-043057-144866/result.md
full_log   : <ISOLATED_HOME>/tmp/agy-codex-runs/20261230-043057-144866/exec.log
=== [Codex Result] ===
# R53-C1 v2 — Independent forensic re-audit

## Binding verdict — `PASS_WITH_AMENDMENTS`

**The numerical remediation passes.** Both P0 defects and the Markov implementation bug are resolved. All eight regenerated CSVs reproduce exactly.

Unconditional scientific acceptance remains subject to corrections in `REPORT.md` and `AUDIT_AMENDMENT.md`, principally concerning P1-02 and P1-03.

**Audit resources:** `0.0` GPU-min. Read-only execution throughout, using the requested frozen Python 3.10.12 environment, `-I -B`, and specified NumPy overlay. No repository files were modified.

## 1. Forensic preservation and isolation

| Check | Result |
|---|---|
| Original v1 runner, seven CSVs and summary JSON | **9/9 SHA-256 matches** against both original audit-log snapshots |
| `CUDA_VISIBLE_DEVICES=""` enforcement | PASS, runner line 37 |
| R52 utility archive SHA-256 | PASS |
| Selected binary64 utility arrays | 20/20 PASS |
| Interior fitted temperatures | 120/120 PASS |
| Regenerated bootstrap index hash | PASS |
| ALOI-CONFIRM, COCO confirm, historical holdouts | Zero accesses during monitored execution |

The runner's only experimental input was the audited R52 utility archive. Source inspection and monitored replay support holdout isolation. Historical filesystem access cannot independently be proven without a contemporaneous access trace.

## 2. Independent numerical reconstruction

I independently reconstructed the channel distributions using integer dynamic programming, evaluated action utilities directly from the eight masks, regenerated the paired bootstrap samples, and reconstructed the Markov trajectories using predictive odds and integer likelihood products.

A separate execution of the submitted runner redirected every output into memory and reproduced all eight CSVs byte for byte.

| v2 CSV | Rows | Numeric cells | `max_abs_err` |
|---|---:|---:|---:|
| `theorem_geometry` | 10 | 180 | 0.0 |
| `exact_tv_horizons` | 20 | 284 | 0.0 |
| `horizon_rx_synthesis` | 110 | 2,720 | 0.0 |
| `paired_horizon_contrasts` | 30 | 330 | 0.0 |
| `bsc_feedback` | 50 | 450 | 0.0 |
| `markov_hmm` | 30 | 330 | 0.0 |
| `w_phase_diagram` | 970 | 16,490 | 0.0 |
| `info_value_diagnostic` | 10 | 60 | 0.0 |
| **Total** | **1,230** | **20,844** | **0.0** |

All **1,240 text fields and 436 missing fields** also matched. The summary JSON reproduced completely apart from execution duration.

### P0-01 and P0-02 — PASS

The corrected equal-prior identity is exact.

\[
G_{\mathcal S}^{*}(H)
=\frac{|K|}{64}\operatorname{TV}(P_{E,\mathcal S}^{(H)},P_{O,\mathcal S}^{(H)}).
\]

| Verification | Result |
|---|---:|
| Valid switching geometries | 231/231 |
| Correctly rejected geometries | 9/9 |
| Negative-\(K\) cases | 3/3 |
| Exact rational gain identities | **8,547/8,547** |
| Corrected oracle-gain cells | 10/10 |
| Pair-symmetry gaps | 10/10 |
| Rational error | **0** |

The unit-utility counterexample gives \(K=1\), \(w_{\rm mid}=1/8\), \(U_{\rm Static}=11/16\), \(U_{\rm Oracle}=45/64\), and gain \(1/64\).

Both validity implementations correctly reject \(u_{\rm aux}=1.5\times10^{-12}\).

### P1-01 — PASS

| Seed | \(\rho\) | Exact ties | v1 flips | v2 flips |
|---:|---:|---:|---:|---:|
| 5302 | .99 | 3,764 | 8 | 0 |
| 5303 | .98 | 4,049 | 24 | 0 |
| 5304 | .95 | 5,135 | 75 | 0 |
| 5305 | .90 | 5,975 | 38 | 0 |
| 5306 | .80 | 7,221 | 48 | 0 |
| **Total** | | **26,144** | **193** | **0** |

Every retained HMM, Full-window and D-window decision matched the independent implementation. Exactly 90 affected CSV values changed from v1, with zero positivity-classification changes.

### P1-04 — PASS

The exact Six maximum over all integers \(H=1,\ldots,16\) occurs at

\[
\boxed{H=9,\quad
\mathrm{TV}_{Six}=\frac{1264849154843}{2199023255552}
=0.5751868024358373.}
\]

The original sampled-grid maximum remains \(H=12\).

All 11,640 operating-weight solver comparisons and 147 additional boundary and orientation tests passed exactly.

## 3. Scientific and reporting dispositions

| Finding | Disposition |
|---|---|
| P0-01 | PASS |
| P0-02 | PASS |
| P1-01 | PASS |
| P1-02 | **Amendment required** |
| P1-03 | **Amendment required** |
| P1-04 | PASS |
| P1-05 | PASS |
| P1-06 | PASS, minor clarification recommended |
| P1-07 | PASS |
| P1-08 | PASS |
| Six previously identified numerical discrepancies | **6/6 corrected** |

### A. P1-02 — Remaining mathematical overstatement

[REPORT.md, lines 22–24](experiments/R53-C1_bifurcation_theory_horizon_synthesis/REPORT.md#L22) requires two corrections.

**Absolute-width compression.** The statement that shrinking \(|K|\) and \(|W|\) requires no sign crossing is false.

An independently verified counterexample holds \(a=1,c=0\) and increases \(b\) from \(0\) to \(3/4\). Then

\[
K:1\rightarrow-1/2,\qquad |W|:1/8\rightarrow1/16.
\]

Both magnitudes shrink despite the sign crossing. The exact condition at fixed \(a\) is

\[
|K+\delta K|<|K|
\iff \delta K(2K+\delta K)<0.
\]

**Iso-\(u_3\) corollary.** Holding \(U\) and \(c\) fixed does not itself require singleton symmetry or pair symmetry. Those additional assumptions establish the constrained identity \(b=U-a-c\), under which the reported derivatives are correct.

The empirical characterization of LearnedAttn as approximately proportional also needs qualification. For VGGT LA COIL relative to Frozen FA, the measured \((a,b,c)\) multipliers are approximately \((5.93,44.41,52.21)\).

### B. P1-03 — Required stress tests remain absent

The new information-value diagnostic is correct.

| QualityGate | Full−BestEval CI+ | Full−Static CI+ | H16 information gain |
|---|---:|---:|---:|
| DINO 3Way | 0/97 | 3/97 | +.003814* |
| DINO COIL | 0/97 | 7/97 | +.004905* |
| VGGT 3Way | 0/97 | 2/97 | +.000534 |
| VGGT COIL | 0/97 | 6/97 | +.001042 |

However, the [original mandatory disposition](rounds/R53/reviews/R53_audit_C1_codex.md#L555) explicitly requires oracle-weight and variance stress tests. The revised report omits their quantitative results.

I independently recovered both.

| QualityGate | Matched oracle-weight H16 gain [95% CI] | Within-fold variance share |
|---|---|---:|
| DINO 3Way | +.003814 [−.011309, .019172] | 90.39% |
| DINO COIL | +.004905 [−.008402, .018059] | 92.76% |
| VGGT 3Way | +.000846 [−.007309, .008401] | 94.59% |
| VGGT COIL | +.001042 [−.005717, .007307] | 93.49% |

All four oracle-weight intervals cross zero. These diagnostics support the proposed multifactor interpretation. The causal wording “stems jointly from” in [REPORT.md line 87](experiments/R53-C1_bifurcation_theory_horizon_synthesis/REPORT.md#L87) should be softened to reflect that evidence.

### C. Report consistency

**All 385 numeric table entries and 64 decimal entries in the report prose match their expected displayed precision.** All six previously identified transcription discrepancies are corrected.

Three documentary issues remain.

- [REPORT.md line 5](experiments/R53-C1_bifurcation_theory_horizon_synthesis/REPORT.md#L5) contains the literal unexpanded bootstrap-hash placeholder. The verified prefix is `6eea5b47fda8be34`.
- The `H=1..64` description should explicitly identify the 20 evaluated horizons. Six covers every integer through 16.
- [AUDIT_AMENDMENT.md line 5](experiments/R53-C1_bifurcation_theory_horizon_synthesis/AUDIT_AMENDMENT.md#L5) repeats the original audit's inconsistent `18,924` total. The seven v1 CSVs contain **19,254 numeric cells**, including 330 Markov cells.

For P1-06, explicitly documenting synchronized action mapping and one message per decision would complete the deployment description.

## Final binding disposition

**`PASS_WITH_AMENDMENTS`**

The corrected central theorem, all eight v2 CSVs, exact-tie Markov implementation, and information-value diagnostic are numerically accepted.

The remaining amendments concern mathematical qualifications, required scientific stress-test disclosures, and documentary accuracy. No numerical regeneration is required.

**Holdouts remained sealed during this audit. GPU consumption was `0.0` GPU-min. No repository files were changed.**
