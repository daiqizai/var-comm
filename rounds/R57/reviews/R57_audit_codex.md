# R57-AUDIT — Independent Scientific Verification

**Instance C · 2026-12-30 · Read-only · 0.0 GPU-min**

## 1. Audit verdict

| Decision | Verdict |
|---|---|
| **Overall audit** | **`INVALID_BUG_FOUND`** |
| **Plan-A push readiness** | **`BLOCKED`** |
| R57-A1 numerical recomputation | PASS |
| R55 primary scientific adjudication | `BOTH_BACKBONES_CONFIRMED` upheld |
| R58 blind-evaluation authorization | WITHHELD |

The archival numerical results reproduce exactly. Publication remains blocked by an incorrect mathematical prediction, inaccurate dataset licensing, erroneous bibliographic metadata and additional reporting discrepancies.

**Isolation verified.** Used the prescribed frozen Python 3.10.12 environment with `-I -B`, `CUDA_VISIBLE_DEVICES=""` and in-memory computations. No repository files were modified. No raw confirmation images or sealed holdouts were accessed.

## 2. Independent numerical verification

### Primary endpoints

Independent reconstruction used 20,000 paired bootstrap draws, 100,000 sign-flip permutations and exact integer summation, followed by independent Holm-2 adjustment.

All utility contrasts below are in **mnat of calibrated log-likelihood utility**.

| Endpoint | Mean | 95% CI | 97.5% CI | One-sided Holm-2 p | Positive / negative | Max abs diff |
|---|---:|---|---|---:|---:|---:|
| E1 VGGT-L | +2.3479 | [1.6186, 3.0976] | [1.5159, 3.2056] | 0.000020 | 75 / 25 | 0 |
| E2 DINOv2-B | +2.0069 | [0.8825, 3.1668] | [0.7261, 3.3261] | 0.000370 | 61 / 39 | 0 |

Both endpoints satisfy their registered MME, confidence-bound and significance requirements.

### Frozen policies and archival consistency

| Independent verification | Coverage | Max abs diff |
|---|---:|---:|
| R54 bundle file and canonical-content SHA-256 | Manifest and R55 receipt | Exact |
| Reconstructed H=16 binary decisions | 19,509,100 / 19,509,100 | 0 |
| Frozen bitmaps and exact decision rates | 300 / 300 | 0 |
| R55 midpoint per-object policy utilities | 10 receivers | 0 |
| R55 grid and midpoint contrast CI bounds | 400 cells | 0 |
| R57 common-weight CSV and JSON | 414 numeric cells each | 0 |
| Recognition-gap CSV | 128 numeric cells | 0 |
| Recognition-gap JSON | 224 statistics | 0 |
| Secondary Holm-4 adjusted p-values | 8 / 8 | 0 |
| Concordance CSV | 600 rounded values | 4.994 × 10⁻⁷ mnat |
| Pearson and Spearman correlations | 2 / 2 | 1.67 × 10⁻¹⁶ |

Independent integer dynamic programming also reproduced the R53-v2 horizon results and H=16 state counts of **289 Full, 194,769 Six and 33 D states**.

### Common-weight reversal

All nine weights were independently evaluated using the authenticated R54 bitmaps and R55 object-level utilities.

| Common w | VGGT-L Δ(Full−Six), mnat | DINOv2-B Δ(Full−Six), mnat |
|---:|---:|---:|
| 0.10 | 0 | 0 |
| 0.15 | +0.1745 | 0 |
| 0.18 | +3.1292 | +1.9909 |
| **0.20** | **+2.6251** | **+2.6908** |
| 0.22 | +1.1708 | +2.1036 |
| 0.25 | 0 | −0.2583 |
| 0.30 | −0.2870 | 0 |
| **0.34** | **−0.2402** | **−1.3928** |
| 0.40 | 0 | 0 |

| Backbone | w | Paired 95% CI (mnat) | Two-sided p | ΔU_full (nat) |
|---|---:|---|---:|---:|
| VGGT-L | 0.20 | [+1.9412, +3.3243] | 0.000010 | +0.4800 |
| DINOv2-B | 0.20 | [+1.4010, +4.1075] | 0.000030 | +0.1992 |
| VGGT-L | 0.34 | [−1.1304, +0.6144] | 0.591754 | +0.5320 |
| DINOv2-B | 0.34 | [−2.4376, −0.4346] | 0.007040 | +0.2519 |

**Both point estimates reverse.** Only DINOv2-B has a strictly negative pointwise confidence interval at 0.34. Total utility continues to favor LA in point estimates on both backbones.

### Shared-object concordance

The archived IDs match the intended 100 distinct physical objects.

| ++ | VGGT+/DINO− | VGGT−/DINO+ | −− | Pearson r | Spearman ρ |
|---:|---:|---:|---:|---:|---:|
| 50 | 25 | 11 | 14 | 0.453519 | 0.394971 |

All quadrant assignments and object identities reproduce exactly.

### Recognition-capability gaps

Independently reconstructed LA−QG paired means and 95% CIs.

| Split / backbone | ΔAcc1 (pp) | ΔAcc3 (pp) | Δu₁ (nat) | Δu₃ (nat) |
|---|---|---|---|---|
| DEV VGGT-L | 11.04 [5.00, 17.15] | 12.50 [5.06, 19.98] | .822 [.591, 1.057] | .924 [.642, 1.210] |
| DEV DINO-B | 3.79 [−1.58, 9.31] | −.63 [−7.52, 6.37] | .216 [−.066, .498] | .025 [−.315, .367] |
| Confirm VGGT-L | 11.27 [6.44, 16.31] | 12.19 [6.10, 18.58] | .655 [.433, .881] | .688 [.427, .953] |
| Confirm DINO-B | 9.25 [4.02, 14.62] | 10.44 [3.56, 17.54] | .365 [.055, .682] | .225 [−.153, .612] |

All 32 LA−QG and QG−FA gap estimates and associated intervals pass. DEV DINO-B similarity does not establish equivalence.

## 3. Categorized findings

### P0 — Publication blockers

**P0-01 — Incorrect Theorem 2 prediction in Intervention 2B**

`CAPACITY_MATCH_DESIGN.md`, line 48.

The stated conditions do not guarantee physical-width compression, rightward midpoint movement or improved recognition.

At fixed \(a\), R53-v2 establishes

\[
\delta K=-2\delta b+\delta c,
\qquad
\delta w_{\rm mid}=\frac{2\delta b+5\delta c}{8a}.
\]

Physical-width compression additionally requires

\[
\delta K(2K+\delta K)<0.
\]

A direct counterexample takes \(a=1\), \(b:0.5\to0.6\), \(c:0.1\to0.05\).

| Quantity | Before | After |
|---|---:|---:|
| K | 0.10 | −0.15 |
| Physical W | 0.0125 | 0.01875 |
| Midpoint | 0.3125 | 0.30625 |

The proposed premises hold, yet physical width increases and the midpoint moves left. Acc3 and u₃ improvements require separate empirical verification.

**Required correction:** Restore the exact signed-width, absolute-width and midpoint conditions from R53-v2.

**P0-02 — Incorrect MVImgNet dataset license**

`DATA_QUALIFICATION_REPORT.md`, line 16, and `R57_summary_zh.md`, line 36.

The [official MVImgNet license statement](https://github.com/GAP-LAB-CUHK-SZ/MVImgNet#license) assigns CC BY-NC 4.0 to the **code**. The dataset has separate [MVImgNet Terms of Use](https://docs.google.com/forms/d/e/1FAIpQLSfU9BkV1hY3r75n5rc37IvlzaK2VFYbdsvohqPGAjb2YWIbUg/viewform), including research-use and redistribution restrictions.

Correct the qualification matrix and establish authorized dataset provenance before R58 acquisition or use. Objectron's license also requires correction to [C-UDA-1.0](https://github.com/google-research-datasets/Objectron#license).

**P0-03 — Incorrect author metadata in the manuscript**

`paper/refs.bib` contains incorrect author initials in seven records, including five cited by the compiled manuscript.

| Reference | Verified author information |
|---|---|
| [Jacoby](https://arxiv.org/abs/2405.01172v4) | Itamar Jacoby |
| [Wang](https://arxiv.org/abs/2612.23055v1) | Xuesong Wang, Xinyan Xie, Runxin Zhang |
| [Xi](https://arxiv.org/abs/2612.06743v1) | Zhiyuan Xi, Kun Zhu, Yuanyuan Xu |
| [Gate3R](https://arxiv.org/abs/2612.41763v1) | ShaoWei Huang et al. |
| [Tarimo](https://arxiv.org/abs/2612.28386v1) | Exaud Tarimo, Huanlai Xing, Lexi Xu, Zonghai Zhu, Li Feng |
| [Luo](https://arxiv.org/abs/2610.34532v1) | Jiawei Luo, Hussein Saleh, Mohamad Assaad |
| [Tillmann](https://arxiv.org/abs/2611.15520v1) | Maximilian H. V. Tillmann, Julian Sündermann, Ahmad Halimi Razlighi, Edgar Beck, Armin Dekorsy |

The underlying works exist. Correct the bibliographic records and regenerate the PDF. The manuscript's own anonymous draft authorship is appropriate.

### P1 — Scientific and reporting amendments

**P1-01 — Incorrect negative-tail quantiles**

`R57-A1/REPORT.md`, lines 55–56.

Thirteen of sixteen displayed quantiles disagree with the independently verified archive. The machine-readable JSON is correct.

| Backbone | Min | p05 | p10 | p25 | Median | p75 | p90 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VGGT-L | −6.33 | −2.91 | −1.81 | −.0014 | +1.98 | +4.31 | +6.98 | +13.22 |
| DINO-B | −13.33 | −6.41 | −5.20 | −1.10 | +1.75 | +5.30 | +9.21 | +24.21 |

Maximum prose discrepancy is **0.9758 mnat**.

**P1-02 — Incorrect receiver parameter counts**

`paper/sections/03_method_protocol.tex`, lines 12–13, and the M2 motivation.

| Backbone | LearnedAttn | QualityGate | Ratio |
|---|---:|---:|---:|
| VGGT-L | 1,052,930 | 180,994 | 5.82× |
| DINO-B | 921,602 | 148,226 | 6.22× |

These are the frozen R54 manifest counts. Correct the approximate ranges and the claimed eightfold capacity difference.

**P1-03 — MVImgNet qualification overstatement**

The five DEV COLMAP records reproduce the reported **37.6°–76.6°** angular spans. The single-camera simulation limitation is honestly disclosed. The SOP sample and qualifying counts also reproduce.

However:

- Adjacent-frame angular differences reach **0.116°**. Total angular span cannot establish zero near-duplicates.
- The [DINOv2 training inventory](https://arxiv.org/pdf/2304.07193) and [VGGT training inventory](https://arxiv.org/html/2503.11651v1) support **no known explicitly listed MVImgNet overlap**. They cannot certify zero image-level overlap. GLDv2 and CO3Dv2 rejection rationales are supported.
- The estimated 460+ objects and 300 eligible disjoint objects remain provisional. Explicitly exclude all inspected DEV qualification objects from blind selection.
- SOP, Objectron and VeRi-776 exclusions are reasonable operational decisions. Describe uCO3D as [turntable-like trajectory capture](https://arxiv.org/abs/2501.07574) and distinguish this from verified mechanical turntable use.

**P1-04 — Capacity matching does not establish clean causal attribution**

`CAPACITY_MATCH_DESIGN.md`, lines 17–48.

The prohibitions on temperature manipulation, artificial matching noise, evaluation peeking and nonsignificance-based equivalence are sound. The shared-cohort joint lock is explicit and appropriate.

Remaining amendments:

- Matching Acc3 alone leaves calibrated utility, training trajectory and representation differences uncontrolled. Remove the unconditional causal-attribution claim.
- Specify the no-eligible-candidate outcome and complete deterministic tie-breaking.
- Intervention 2B has unequal additional fusion parameters. Restrict parameter-matching claims to 2A.
- Guarantee identical singleton scoring, gallery and calibration parameters before claiming exact per-object \(\Delta u_1=0\).

**P1-05 — Manuscript inference and freezing precision**

`paper/sections/03_method_protocol.tex`, lines 23–24.

The registered decision count is correct. Clarify that the public manifest contains bitmap hashes and metadata, while the bitmap payload resides in the frozen bundle. M2/M3 secondary geometry tests use **20,000 paired swaps**, with 19,999 valid DINO bootstrap draws. The 100,000 sign-flip description applies to the linear contrasts.

### P2 — Presentation and reproducibility

- **Figure clipping.** Both figure formats reproduce exactly in memory, including all 21 PDF streams. Panel (b) clips the DINO-LA lower CI at \(w=0.25\), whose true bound is −1.6617 mnat against a −1.5 axis limit.
- **Bibliography count.** `refs.bib` contains 23 entries, of which 18 are cited. Correct the README and Chinese summary.
- **Diagnostic interpretation.** Label the common-grid significance results as pointwise diagnostics. At \(w=0.34\), DINO's total-utility CI is [−0.0066, +0.5156] nat.
- **Provenance.** Reconcile the summary's R56 continuation SHA `405f093cc` with inspected local HEAD `86584291d`. The R56 paper-package contents agree.
- **Publication hygiene.** The audit prompt itself contains a private runtime path on line 9. Exclude or sanitize that prompt before publication.

## 4. Manuscript and hygiene verification

| Check | Result |
|---|---|
| Standard TV normalization and centered gain \(\lvert K\rvert TV/64\) | PASS |
| Matched first/pairwise moments \(1/2,3/8\) | PASS |
| \(u_0=0,\ a/2>10^{-12},\ u_1>10^{-12}\) normalization domain | PASS |
| Exact \((D,E)\) sufficiency and lossy D distinction | PASS |
| Six maximum at H=9 and D retention at H=16/64 | PASS |
| R56-v4 historical numerical bounds | PASS |
| IEEE PDF | 6 pages, 136,060 bytes, intact |
| PDF rendering, embedded fonts and references | PASS |
| LaTeX inputs, citation keys and shell syntax | PASS |
| Fresh compilation | NOT_RUN under read-only isolation |
| Markdown tables | 5 tables, 31 data rows, 0 malformed |
| Relative links and images | 27/27 resolve |
| Private paths in 20 intended public deliverables | 0 |
| Private paths in audit prompt | 1 — exclude or sanitize |
| GPU expenditure | 0.0 GPU-min |
| Remaining recorded authorization | 42.4126 GPU-min |

## 5. Final disposition

| Deliverable | Disposition |
|---|---|
| R57-A1 numerical evidence | **PASS** |
| R57-A1 report and figure | AMEND |
| R57-M1 dataset qualification | **BLOCKED** |
| R57-M2 intervention design | **BLOCKED** |
| IEEE manuscript mathematical foundation | PASS |
| IEEE manuscript bibliography and protocol reporting | **BLOCKED** |
| Chinese summary | AMEND |
| R55 blind confirmation | **UPHELD** |
| Holdout custody | PRESERVED |
| **Overall R57** | **`INVALID_BUG_FOUND`** |
| **Plan-A publication** | **`BLOCKED`** |

**Binding recommendation:** Correct the P0 and P1 findings, regenerate the affected documents and figure, and obtain an independent closure audit before publication. No R55 rerun, new confirmation access or GPU expenditure is required to resolve these findings.

**Independent read-only audit complete. No files were changed, committed or pushed.**