# R56-AUDIT-PAPER — Independent Scientific Audit

## 1. Audit verdict

**`INVALID_BUG_FOUND` — Block final Plan-A push pending correction.**

The underlying R55 blind confirmation **survives independent recomputation**. Both primary endpoints and all eight secondary mechanism tests reproduce successfully.

The R56 paper package nevertheless contains two material mathematical errors, numerical transcription and attribution defects, unsupported engineering generalizations, and literature-record inaccuracies. These affect the proposed manuscript’s scientific claims.

**No retraining, recalibration, GPU execution, additional confirmation attempt, or holdout access is required to correct them.**

## 2. Numerical cross-check summary

I used the specified frozen Python 3.10 interpreter with `-I -B`, `CUDA_VISIBLE_DEVICES=""`, and independent in-memory calculations. No files were created, modified, or deleted. Neither sealed confirmation dataset was accessed.

### Verification coverage

| Audit component | Independently checked | Result |
|---|---:|---|
| R56 numerical tokens inventoried across six files | 2,552 | Includes indices, identifiers and plotting constants |
| Explicit numerical and documentary comparisons | 794 | **4 direct numerical discrepancies**, additional qualification defects below |
| Frozen R54 policy decisions | 19,509,100 | All 300 reconstructed bitmap hashes match |
| R55 derived per-object utilities | 8,000 | Maximum difference `8.88e-16` |
| R55 Table A / Table B numeric cells | 828 / 419 | Reproduced |
| R55 BSC / Markov numeric cells | 350 / 480 | Reproduced |
| R53 horizon-table numeric cells | 284 | Maximum difference `1.11e-16` |
| R44 state-identification rows | 67 | Reproduced |
| R52 per-SNR statistical fields | 240 | Reproduced |
| R56 literature URL occurrences | 23 | All 13 distinct URLs supported locally |
| Distinct cited arXiv IDs | 12 | All supported by local records |
| Relative Markdown links | 9 | All resolve |

The 794 comparisons comprise 579 decimal, percentage and scientific-notation checks plus 215 integer and fraction checks. These counts exclude presentation-only constants from the scientific assertion total. Three documentary assertions lack independent verification from the supplied records.

### Primary endpoints

| Endpoint | Recomputed mean, nat | 95% CI | 97.5% CI | Exact sampled Holm-2 p | Positive |
|---|---:|---|---|---:|---:|
| E1 VGGT-L | 0.002347854241 | [0.001618593, 0.003097595] | [0.001515937, 0.003205566] | 2/100001 | 75/100 |
| E2 DINOv2-B | 0.002006865777 | [0.000882483, 0.003166844] | [0.000726149, 0.003326118] | 37/100001 | 61/100 |

Both exceed their registered MMEs. The shared-cohort correlation is `0.4535188813`, with 14 objects negative on both backbones.

**Joint adjudication remains `BOTH_BACKBONES_CONFIRMED`.**

### Secondary mechanisms

Independent reproduction used 20,000 paired bootstrap draws, 100,000 sampled sign flips for the linear statistics, and 20,000 swaps for nonlinear statistics.

| Diagnostic | VGGT-L estimate [95% CI] | Holm-4 p | DINOv2-B estimate [95% CI] | Holm-4 p |
|---|---|---:|---|---:|
| M1 ΔK | 0.5840 [0.4050, 0.7669] | 0.000040 | 0.4742 [0.2151, 0.7399] | 0.000580 |
| M2 Δwidth | 0.0313 [0.0217, 0.0526] | 0.000100 | 0.0553 [0.0322, 0.0893] | 0.000200 |
| M3 Δmidpoint | −0.1360 [−0.2380, −0.0926] | 0.000100 | −0.1900 [−0.3702, −0.1125] | 0.000200 |
| M4 Δ(Full−Static) | 0.01081 [0.00595, 0.01574] | 0.000090 | 0.01493 [0.00323, 0.02729] | 0.008170 |

**8/8 confirmed.** Nonlinear bootstrap validity reproduces at `20,000/20,000` and `19,999/20,000`.

### Mandatory R44 figure constants

| Script constant | Independent result | Assessment |
|---|---:|---|
| `0.768938` | 0.7689378405142422 | Correct rounding |
| `0.75745039` | 0.7574503867540424 | Correct rounding |
| `+297.1 mnat` | +297.060074 | Correct |
| `27.7×` | 27.662994× | Correct |
| `ρ < 0.943` | ρ* = 0.943402807 | Conservative rounding |
| `+105 to +312 mnat` | +105.001374 to +311.939317 | Correct for selected schemes, qualification required |

I independently enumerated all **8,656,417** reachable `Six` classes at `H=32` and computed the Gaussian QDA limit. The figure’s 200 paired object contrasts and eight net-utility bars also reproduce.

### GPU quota and custody

| Ledger | Verified |
|---|---:|
| Previous window | 359.9268 / 360.0000 GPU-min |
| Previous remaining | 0.0732 |
| R54 DEV freeze | 12.4599 |
| R54 rehearsal | 3.4018 |
| R55 blind run | 1.7257 |
| Supplementary consumed | **17.5874 / 60.0000** |
| Supplementary remaining | **42.4126 — 70.6877%** |
| ALOI-BIFURC-CONFIRM | 1/1 consumed |
| Legacy ALOI-CONFIRM | 0/1 recorded sealed |
| COCO confirmation | 0/128 recorded sealed |
| Original historical holdouts | 18/18 recorded locked |

Evidence includes `QUEUE.json:7515–7540,7569–7588`, `DATASETS.csv:130,163–165`, R55 `run_receipt.json`, and the R54 public manifest.

Custody verification is documentary. Historical physical access and extraction history cannot be independently established from these records.

---

## 3. R55 amendment and anti-overclaim compliance

| Amendment | Assessment | Finding |
|---|---|---|
| P1-01 — Negative tails | **Partial** | Counts reproduce. Literature still conflates negative contrasts with recognition failures. |
| P1-02 — Auxiliary index and curvature | **FAIL** | Correct `u[1]` and K identity appear, but the arbitrary-asymmetric width identity is false. |
| P1-03 — Scale decomposition | **Partial** | Log shares reproduce. Matrix correctly labels them descriptive. Advisor report needs the same qualification. |
| P1-04 — QG versus FA | **Partial** | Reversal reproduces. Literal `≤2.68e−8` bound is slightly false. |
| P1-05 — Stress tests | **PASS** | Correctly describes insufficient evidence of positive QG gain, one-bit action corruption and conditional Markov intervals. |
| P1-06 — DEV versus confirmation | **Partial** | Recognition CIs and switching bands reproduce. Literature conflates analytical iso-`u3` with iso-`Acc3`. |
| P2 — Statistical precision | **Partial** | Monte Carlo, profitability and selection qualifications largely survive. Retention denominator, custody and interval-family notes remain incomplete. |

The package correctly credits classical binary decision theory and generally preserves the closed-set, turntable-only external-validity boundary. Its finite-history and engineering universality claims still require substantive correction.

---

## 4. Categorized findings

References below are relative to `rounds/R56/`.

### P0 — Publication-blocking mathematical defects

#### P0-01. Incorrect matched pairwise probability

**Location:** `literature/R56_lit_novelty_distinction.md:15`

The document states `1/4` for the two-packet joint arrival probability.

Independent calculation from both registered eight-mask probability vectors gives

\[
P(X_i=1)=\frac12,\qquad
P(X_i=X_j=1)=\frac38.
\]

For example, under environment E, masks `110` and `111` contribute `(3+9)/32 = 3/8`.

**Fix:** Replace `1/4` with `3/8`. Clarify that both channels have correlated packet arrivals. The parity-triple analogy does not establish pairwise independence here.

#### P0-02. False universal sufficiency theorem for D

**Locations:**

- `paper/PAPER_OUTLINE_AND_ABSTRACT_en.md:10,12,29,43,46`
- `literature/R56_lit_novelty_distinction.md:15,24,29,40`
- `summary/ADVISOR_DECISION_REPORT_R54_R56_zh.md:15,61`
- `summary/R56_summary_zh.md:20`
- `paper/reproduce_paper_figures.py:93`

The manuscript repeatedly calls `D` an exact sufficient statistic. Its own likelihood-ratio equation disproves this.

\[
\log\Lambda
=D\log3+E\log(11/9),\qquad E=N_3-N_0.
\]

At `H=16`,

| Statistic | TV | Relative to Full |
|---|---:|---:|
| Full | 0.8146427885 | 100% |
| D | 0.7941664966 | 97.4865% |
| Six | 0.5633930561 | 69.16% |

`D` loses information. Two histories consisting entirely of `000` and entirely of `111` have identical `D=0` but opposite likelihood ratios.

Additionally, `Six` outperforms `D` at every integer horizon from 1 through 5.

**Fix:** Reserve exact sufficiency for `(D,E)` or the likelihood ratio. Rename the proposed result **“Finite-horizon information retention of a one-dimensional counter.”** State that D requires 6 bits at `H=16`, 7 at `H=32`, and 8 at `H=64`.

#### P0-03. Incorrect arbitrary-asymmetric switching-width theorem

**Locations:**

- `paper/PAPER_OUTLINE_AND_ABSTRACT_en.md:18,28,44–45`
- `paper/CLAIM_EVIDENCE_MATRIX.md:12`
- `summary/ADVISOR_DECISION_REPORT_R54_R56_zh.md:19–20`

The identity

\[
K=3u_1-3u_2+u_3=u_1\kappa_3
\]

is correct under the registered definitions. However, `u1` is the mean singleton utility, while `u[1]` is the specific auxiliary singleton for pair `110`.

Consequently,

\[
W_{\rm signed}
=\frac{K}{8u[1]}
=\frac{u_1}{u[1]}\frac{\kappa_3}{8}.
\]

The manuscript drops the factor \(u_1/u[1]\).

A counterexample is \(u=(0,1,2,0,3,0,0,0)\). It gives `K=6`, signed width `0.75`, and `κ3/8=0.375`.

Furthermore, the registered M2 statistic uses **unsigned** width. I found 21 VGGT and 969 DINO valid QG bootstrap draws with negative K. The published CIs reproduce using `abs(K)/(8a)`.

**Fix:** Separate signed width, unsigned physical width, and the empirically observed singleton-symmetric specialization. Explicitly state `110 → 001 → u[1]`.

Restore the constrained iso-`u3` assumptions from R53 `REPORT.md:20–24`, including fixed `(U,c)`, `b=U−a−c`, and the sign conditions `2U>3c` and `2U+3c>0`. The derivative signs do not follow from iso-`u3` alone.

---

### P1 — Material scientific and numerical corrections

#### P1-01. Incorrect R54 DEV break-even attribution

**Location:** `summary/ADVISOR_DECISION_REPORT_R54_R56_zh.md:29,38`

The values `11.32/10.39` belong to the R53 out-of-fold analysis, documented in R53 `REPORT.md:72,75`.

The R54 frozen pooled DEV calculation gives

| Backbone | R54 one-bit break-even, mnat/bit |
|---|---:|
| VGGT-L | 9.997089697 |
| DINOv2-B | 9.546328007 |

**Fix:** Replace with `10.00/9.55`, or explicitly relabel the existing values as R53 out-of-fold estimates. Preserve R55’s correct `12.21/10.62`.

#### P1-02. Unsupported horizon coverage and peak claims

**Locations:** `paper/PAPER_OUTLINE_AND_ABSTRACT_en.md:18,29,46,82`, `literature/R56_lit_novelty_distinction.md:15`, `paper/reproduce_paper_figures.py:85`.

The archived R53 CSV contains **20 horizons**, `{1,…,16,24,32,48,64}`. `Six` is available at `1…16`, supplemented by R44 at 32.

Its TV increases from `0.573200` at H=10 to `0.574672` at H=11. The asymptotic value `0.514901` is a limit, not a finite-horizon upper bound.

**Fix:** State that H=9 maximizes the enumerated `1…16` grid. Remove unqualified monotonic decay, global-maximum and exhaustive `H=1..64` claims.

#### P1-03. Engineering dominance overclaimed

**Locations:**

- `literature/R56_lit_novelty_distinction.md:15,41`
- `paper/PAPER_OUTLINE_AND_ABSTRACT_en.md:18,65`
- `paper/CLAIM_EVIDENCE_MATRIX.md:22,29–31`
- `summary/ADVISOR_DECISION_REPORT_R54_R56_zh.md:23,49`
- `paper/reproduce_paper_figures.py:225–230`

R44 explicitly withdrew universal necessary-and-sufficient engineering claims in `REPORT.md:204`.

Concrete counterexamples include:

- L3 interleaving at `ρ=0.95` loses `1.252 mnat` against one-block Full.
- L1 `RS31_pca256_fp32` gains only `3.537 mnat`, with CI `[−30.486,+35.753]`.
- The L3 `+311.939 mnat` endpoint is an analytical INT8-AAB counterfactual.
- L3 `Full + Rep-5` remains positive at the joint stress point where `D + Rep-5` reaches zero.
- The `+387 mnat` endpoint comes from L1. Restricting the counterfactual to L2–M1 gives a maximum of `+377.756 mnat`.

**Fix:** Restrict dominance statements to R44’s measured COIL-100 configurations, tested budgets, gross utility, and residual-correlation model. Specify three-block interleaving with **+2 blocks of delay**. Identify the counterfactual in the figure itself.

#### P1-04. Literature status and license errors

**Locations:** `literature/R56_lit_novelty_distinction.md:14,24,26,28,31–34,49`, `summary/R56_summary_zh.md:16`, `summary/ADVISOR_DECISION_REPORT_R54_R56_zh.md:18`.

All twelve arXiv IDs have local evidence. **No invented paper ID was detected.** Publication and license assertions require corrections.

| Record | Required correction |
|---|---|
| Wang et al. | The local `q2` record says submitted to IEEE. The [full text](https://arxiv.org/html/2612.23055v1) identifies a **preliminary version** accepted at GLOBECOM. Distinguish the versions. Its convex-order inequality also permits equality. |
| Bo et al. | Identify ICC Workshop 2025 as the preliminary version, consistent with the [paper](https://arxiv.org/html/2506.07391v1). |
| Jacoby & Zamir | Distinguish initial submission on 2024-05-02 from [v4 on 2025-01-18](https://arxiv.org/abs/2405.01172) and the [ISIT 2024 publication](https://cris.iucc.ac.il/en/publications/frame-codes-for-the-block-erasure-channel/). |
| Ahmed & Wagner | The [journal issue](https://dblp1.uni-trier.de/rec/journals/tit/AhmedW12.html) is IEEE TIT 58(3), 1328–1344, **2012**. Retain the correct 2011 DOI. |
| Licenses | [Tarimo](https://arxiv.org/html/2612.28386v1), [Bo](https://arxiv.org/html/2506.07391v1), and [Jacoby](https://arxiv.org/abs/2405.01172) use CC BY 4.0. Line 49 incorrectly lists them under arXiv’s perpetual non-exclusive license. |

The general Blackwell–Le Cam attribution is appropriate. The [van Rooyen paper, §4.1](https://arxiv.org/html/2611.00510v1) uses a normalization that warrants an explicit TV definition in R56.

#### P1-05. R55 interpretation regressions

**Locations:** `literature/R56_lit_novelty_distinction.md:16,43`, `paper/CLAIM_EVIDENCE_MATRIX.md:17–18,21,32,34`, `summary/ADVISOR_DECISION_REPORT_R54_R56_zh.md:22,47`.

Required corrections:

- Replace `|Δu1| ≤ 2.68e−8` with approximately `2.6820e−8`, or the valid bound `≤2.69e−8`. The underlying maximum is `2.6820004162e−8`.
- Specify that the percentages `58.8%/41.2%` and `20.1%/79.9%` are descriptive log-ratio shares. They do not identify causal contributions to observed communication gain.
- Separate analytical iso-`u3` from empirical approximate DEV `Acc3` similarity.
- At `w=0.34`, distinguish CI-positive **VGGT Full−MargRand** from CI-positive **DINO Full−Six**. The complementary two comparisons cross zero.
- Explicitly identify the common-weight reversal as a point-estimate reversal.

The exact negative-tail breakdown is:

| Diagnostic | VGGT | DINO |
|---|---:|---:|
| Negative between-receiver contrast | 25 | 39 |
| Of these, LA `u3<0` | 18 | 23 |
| Of these, LA `u3≥0` | 7 | 16 |
| Of these, LA Full−Six positive | 7 | 22 |
| LA Full−Six negative across all objects | 26 | 24 |

The two VGGT groups of seven are different sets. Their intersection contains only five objects.

#### P1-06. Markdown tables silently discard scientific qualifications

**Locations:** `literature/R56_lit_novelty_distinction.md:14–16,26`, `paper/CLAIM_EVIDENCE_MATRIX.md:12,17`.

Independent Markdown parsing confirms that unescaped absolute-value bars split these table rows into additional cells. The rendered tables truncate equations, evidence and caveats, including the QG reversal.

**Fix:** Use `\lvert … \rvert` in mathematical expressions and `abs(...)` inside inline code. Validate the rendered tables after correction.

#### P1-07. Gate-C regression test overinterpreted

**Locations:** `paper/CLAIM_EVIDENCE_MATRIX.md:36`, `paper/PAPER_OUTLINE_AND_ABSTRACT_en.md:51`.

R54 `test_r54_protocol.py:116–143` changes the **DEV aggregation order**, reproducing a synthetic sign reversal of `−0.003085987` versus `+0.003085987`. It demonstrates zero drift when consuming the frozen bitmap.

It does not demonstrate a formal `CONFIRMED ↔ FALSIFIED` adjudication reversal caused by fitting policies to confirmation utilities.

**Fix:** Describe the actual synthetic regression test and its demonstrated protection scope.

---

### P2 — Precision and documentary corrections

| Location | Finding and surgical fix |
|---|---|
| `paper/CLAIM_EVIDENCE_MATRIX.md:23` | Direct R52 M2−M1 bootstrap upper LPIPS endpoint is `−0.011148902791`. Display `−0.0111` at four decimals, or preserve the audited five-decimal `−0.01115`. |
| `paper/CLAIM_EVIDENCE_MATRIX.md:4` and outline `:4` | Remove blanket `max_abs_err=0.0` across previous audits. R43 and R44 record nonzero floating-point differences. |
| Matrix `:13,22` | Replace strict `≤2.22e−15` with `≈2.22e−15` or `≤2.23e−15`. The recorded maximum is `2.220446049250313e−15`. |
| Matrix `:18–20`, outline `:53,61–62` | Define D retention as `(D−Static)/(Full−Static)` for denominator `>1e−12`. Identify 97.5% intervals as Bonferroni intervals targeting 95% family coverage. State that Markov uncertainty excludes trajectory-seed variation. |
| Matrix `:20` | Mean dwell is 10 blocks specifically at `ρ_stay=0.90`, and exceeds 10 at larger tested values. |
| Figure script `:69–72,225–230` | Replace rounded hardcoded constants with full-precision audited values or explicitly identified immutable audit references. The R44 path is currently unused. |
| Advisor `:8,59`, summary `:4,35–36` | Label sealing as recorded custody. Remove premature synchronization/completion claims while the independent audit and push remain pending. |
| Literature `:3`, summary `:15` | The four JSON records support the searches but do not independently prove all request timings. Retain the `3.5 s` statement as an execution attestation. |

---

## 5. Final disposition

| Dimension | Verdict |
|---|---|
| R55 numerical integrity | **PASS** |
| Frozen policy reconstruction | **PASS** |
| Primary and secondary adjudications | **PASS** |
| GPU ledger | **PASS** |
| Holdout documentary custody | **PASS** |
| Figure data and displayed rounding | **PASS_WITH_AMENDMENTS** |
| Literature traceability | **PASS_WITH_AMENDMENTS** |
| Mathematical scope and manuscript consistency | **INVALID_BUG_FOUND** |
| Final Plan-A publication readiness | **BLOCKED** |

**Required action:** Correct all P0 and P1 findings, incorporate the P2 precision fixes, regenerate the figure with corrected terminology, and repeat the read-only consistency audit before publication.

The empirical discovery remains defensible. The proposed universal sufficiency theorem and unrestricted asymmetric-width identity do not.

**Audit execution:** CPU only, zero GPU-minutes, zero file modifications, zero sealed-data access, zero Git operations.