# R56-AUDIT-PAPER-v3 — Independent Closure Audit

**Round 56 · Instance C · 2026-12-30 · Read-only · 0.0 GPU-min**

## 1. Audit verdict

| Decision | Verdict |
|---|---|
| **Overall audit** | **`INVALID_BUG_FOUND`** |
| **Final Plan-A push readiness** | **`BLOCKED`** |
| v2 finding closure | 6 CLOSED / 3 PARTIAL |
| R55 empirical adjudication | `BOTH_BACKBONES_CONFIRMED` upheld |
| Additional GPU experiments required | None |

The v3 revision resolves the principal statistical, literature, engineering-scope and figure defects. Three findings remain incompletely closed, concerning mathematical domain qualifications and literal numerical precision guarantees.

The empirical discovery survives independent recomputation.

**Execution isolation:** Verified branch `explore/semcom-lead-20261227`, HEAD `e7c6d0447551856fe5be0eebc5a41a2ac2424b5e`. Used the specified frozen Python 3.10.12 with `-I -B`, empty CUDA visibility and in-memory verification. No repository modifications, GPU execution, sealed-image access, holdout-manifest access or publication operations occurred.

## 2. Closure table

File references are relative to `rounds/R56/`.

| Key | File |
|---|---|
| L | `literature/R56_lit_novelty_distinction.md` |
| O | `paper/PAPER_OUTLINE_AND_ABSTRACT_en.md` |
| M | `paper/CLAIM_EVIDENCE_MATRIX.md` |
| A | `summary/ADVISOR_DECISION_REPORT_R54_R56_zh.md` |
| S | `summary/R56_summary_zh.md` |
| F | `paper/reproduce_paper_figures.py` |

| Finding | Status | Independent assessment |
|---|---|---|
| **P0-v2-01** | **PARTIAL** | **L:15,40 · O:18,28,44–45 · M:12 · A:15,19–20.** Normalization, signed/unsigned formulas, homogeneity and interior likelihood threshold corrected. A:19 omits the auxiliary-slope domain. O:45 retains an insufficiently qualified positive-derivative specialization. |
| **P0-v2-02** | **CLOSED** | **L:4,14,26,40 · O:34 · S:20.** Correct standard TV convention, unit-loss improvement TV/2, symmetric-regret scaling and centered gain. The [van Rooyen §4.1](https://arxiv.org/html/2611.00510v1) notation discrepancy is explicitly acknowledged. |
| **P1-v2-01** | **CLOSED** | **L:15,41 · O:65 · M:22,29–31 · A:23,49 · F:267–275.** Zero-correlation magnitudes correctly scoped. Comparative competitiveness, inconclusive L1 PCA256 result and analytical INT8-AAB status preserved. |
| **P1-v2-02** | **CLOSED** | **O:61 · M:18 · A:37.** Both retrospective QG intervals cross zero at `w=0.34`. Static(dev), retrospective fixed and exploratory comparators correctly distinguished. LA-only positive lower bounds at `w=0.20` verified. |
| **P1-v2-03** | **CLOSED** | **L:14,16,24,28–31 · A:18 · S:19.** Consistent with [Wang Theorem 1](https://arxiv.org/html/2612.23055v1), [Tarimo §II-B](https://arxiv.org/html/2612.28386v1), [Bo §III](https://arxiv.org/html/2506.07391v1) and [Luo §V](https://arxiv.org/html/2610.34532v1). |
| **P2-v2-01** | **PARTIAL** | **O:4 · M:4,13,22.** Historical residual categories correctly separated. Several rounded values remain invalid as strict upper bounds. |
| **P2-v2-02** | **PARTIAL** | **A:4,21,53,63 · O:4 · M:4,15 · S:10–11.** Blanket zero-error wording removed and R55 rounding note retained. R50's rounded residual remains understated where used as a bound. |
| **P2-v2-03** | **CLOSED** | **F:62–74,182–217,267–275,290–295.** PNG exact parity, PDF stream parity, annotation clearance, audit references, expanded counterfactual wording and relative console paths all verified. |
| **P2-v2-04** | **CLOSED** | **L:16 · O:51 · M:14 · S:10.** Correct distinction between 19,509,100 decisions and 300 bitmaps. All 300 reconstructed SHA-256 digests match. |

## 3. Regression verification summary

### Figure reproduction

Executed the unmodified figure source with output redirected to memory and filesystem writes blocked.

| Verification | Result |
|---|---|
| PNG dimensions | 4500 × 2970 |
| PNG byte parity | **PASS**, 998,139 bytes |
| PDF decompressed page-content parity | **PASS**, 55,096 bytes |
| PDF complete stream parity | **PASS**, 15/15 streams |
| PDF excluding creation-date metadata | Byte-identical |
| Maximum DINO contrast | +24.205071 mnat |
| PNG annotation lower edge | +25.655880 mnat |
| PDF annotation lower edge | +25.912457 mnat |
| Minimum clearance above marker | 22.02 px PNG / 6.64 pt PDF |
| Annotation–scatter bounding-box overlaps | **0** |
| Panel (d) annotation–bar overlaps | **0** |
| Repository-relative console output | **PASS** |

Archived PNG SHA-256

`7ddab3023d33c25e9e5947b39642eaf63c1fa8d7012bd0a14c26d3b43f03bb3c`

Independent enumeration reproduces the R44 H=32 Six accuracy `0.7689378405142422` across 8,656,417 reachable classes. Independent Gaussian QDA integration gives `0.7574503867540423`, agreeing with the recorded precision.

Both references at `rounds/R44/reviews/R44_audit_C1_codex.md:173,239–245` are appropriate.

### Markdown and publication hygiene

| File | Tables | Data rows | Malformed rows |
|---|---:|---:|---:|
| L | 2 | 14 | 0 |
| O | 1 | 5 | 0 |
| M | 1 | 12 | 0 |
| A | 1 | 8 | 0 |
| S | 0 | 0 | 0 |
| **Total** | **5** | **39** | **0** |

- **0** discarded Markdown table cells.
- **11/11** relative link and image occurrences resolve across nine distinct destinations.
- **0** private-path leaks across all six deliverables, archived artifacts, decompressed PDF streams, PNG data and reproduction console output.

### Scientific and numerical consistency

| Independent recomputation | Result |
|---|---|
| Exact rational switching-geometry checks | 5,103/5,103 PASS |
| Binary experiment-value checks | 2,025/2,025 PASS |
| Full/D/E horizon enumeration | 20/20 PASS |
| Six enumeration | H=1–16 and H=32 PASS |
| Frozen decisions | 19,509,100 PASS |
| Bitmap hashes | 300/300 PASS |
| DEV and confirmation receiver geometries | 20/20 PASS |
| Derived R55 object utilities | 8,000 PASS |
| Table A/B targeted contrast and CI fields | 360 PASS |
| Primary endpoints | 2/2 PASS |
| Secondary mechanism tests | 8/8 PASS |

The maximum independently reconstructed utility discrepancy was `8.88e-16`. The targeted Table A/B discrepancy was `5.03e-17`.

**Primary confirmation results**

| Endpoint | Mean, mnat | 95% CI, mnat | Exact Holm-2 p |
|---|---:|---:|---:|
| VGGT-L | +2.347854 | [1.618593, 3.097595] | 2/100001 |
| DINOv2-B | +2.006866 | [0.882483, 3.166844] | 37/100001 |

The VGGT M4 Holm-4 rational-versus-binary64 discrepancy independently reproduces at exactly `1.3552527156068805e-20`.

**Engineering counterexamples**

| Configuration | Recomputed advantage, mnat |
|---|---:|
| L3 interleaving, ρ=0 | +297.060074 |
| L3 interleaving, ρ=0.90 | +8.235084 |
| M1 interleaving, ρ=0.98 | +0.522064 |
| L3 interleaving, ρ=0.95 | −1.251726 |

The `19.9×–59.2×` range reproduces specifically at zero correlation. The advantage is piecewise affine overall and linear on the active branch approaching each crossing.

**Common-weight QG comparisons at `w=0.34`**

| Contrast, mnat | VGGT-L | DINOv2-B |
|---|---:|---:|
| Full − Static(dev) | +0.456 | +6.966 |
| Full − BestFixedEval* | +0.456 | −4.040 |
| Full − Six | +0.240 | +1.393 |
| Full − MargRand | +1.317 | +1.791 |

All revised comparator qualifications agree with `table_a_common_weight.csv:11,21`.

**Resource accounting:** `17.5874 / 60.0000` GPU-min consumed, `42.4126` remaining. Documentary custody remains consistent with the v2 audit. Physical historical non-access was outside this read-only verification.

## 4. Remaining findings

### P0-v2-01 — Mathematical scope remains incomplete

**A. Missing auxiliary-slope domain in the advisor report**

A:19 presents the geometry for arbitrary eight-mask utilities without stating the registered condition \(a/2>10^{-12}\).

Consider

\[
u=(0,0,1,0,1,0,0,1).
\]

Here \(u_1=2/3>10^{-12}\), while \(a=u_{[1]}=0\). The normalized curvature exists, but both displayed width formulas divide by zero.

`experiments/R54-LOCK_bifurc_confirm_protocol/bifurc_core.py:310–322` explicitly rejects this geometry.

**Required amendment:** Restore \(u_0=0\) and \(a/2>10^{-12}\) at A:19, consistent with O:44 and M:12.

**B. Positive physical-width derivative requires both inequalities**

O:45 correctly gives the general signed and physical derivatives. Its concluding specialization states positivity under \(K>0\), without explicitly carrying forward \(2U>3c\).

The admissible constrained example

\[
U=c=a=1,\qquad b=-1
\]

gives \(K=4>0\), but

\[
\frac{\partial W}{\partial a}
=\frac{2-3}{8}=-\frac18.
\]

The preceding signed-derivative clause contains the missing condition. L:15 and A:20 also preserve it.

**Required amendment:** State the positive specialization explicitly under \(K>0\) **and** \(2U>3c\). Retain separate treatment of the sign crossing.

### P2-v2-01 and P2-v2-02 — Rounded residuals used as literal bounds

The v3 values reproduce to the requested significant figures. However, the following strict bounds are numerically false.

| Quantity | Recorded discrepancy | Stated bound | Safe bound |
|---|---:|---:|---:|
| R44 break-even ρ* | 3.4416913763379853e−15 | 3.44e−15 | 3.45e−15 |
| R44 fraction of Full | 4.480305015874819e−13 | 4.48e−13 | 4.49e−13 |
| R43 R26-export curvature | 1.91298e−10 | 1.91e−10 | 1.92e−10 |
| R50 paired contrasts | 5.551115123125783e−17 | 5.55e−17 | 5.56e−17 |

Exact historical evidence:

- `rounds/R44/reviews/R44_audit_C1_codex.md:72,78–79,85,94`
- `rounds/R43/reviews/R43_audit_C1_codex.md:85–99`
- `rounds/R50/reviews/R50_audit_V1_codex.md:71,76`

The stationary/HMM utility bound `≤2.23e−15` is valid. R51–R52 zero-error records are valid.

**Required amendment:** Use approximate equality for nearest-rounded discrepancies or round outward for upper bounds. The same convention should apply to the displayed breakpoint range, whose M1 endpoint is `0.9833899559195144` according to the R44 audit:511.

These differences have no scientific effect.

### Minor cross-file clarification

O:78 describes all four curves across 20 horizons, although Six is available only at `H=1..16` and the separate R44 `H=32` point. Align this figure-map description with O:46, M:13 and F:114–121.

## 5. Final disposition

| Dimension | Disposition |
|---|---|
| Matched-moment erasure geometry | PASS |
| Curvature normalization and derivative scope | AMENDMENT REQUIRED |
| Classical binary experiment value | PASS |
| Finite-history information retention | PASS |
| Literature channel assumptions | PASS |
| Engineering competitiveness | PASS |
| Common-weight comparator interpretation | PASS |
| Frozen decisions and bitmap identity | PASS |
| R55 primary and secondary confirmation | PASS |
| Historical precision guarantees | AMENDMENT REQUIRED |
| Figure reproduction and presentation | PASS |
| Markdown, links and private-path hygiene | PASS |
| GPU ledger and documentary custody | PASS |
| **Overall R56-PAPER-v3** | **`INVALID_BUG_FOUND`** |
| **Final Plan-A push readiness** | **`BLOCKED`** |

**Final recommendation:** Complete the mathematical and precision wording amendments, then perform a targeted read-only closure check. No retraining, additional confirmation access, figure regeneration or GPU expenditure is required.

The remaining **42.4126 GPU-min** authorization and all recorded holdout locks are preserved.

**Audit completed independently and read-only. No files were changed, committed or pushed.**