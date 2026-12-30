# R56-AUDIT-PAPER-v4 — Final Closure Audit

**Round 56 · Instance C · 2026-12-30 · Read-only · 0.0 GPU-min**

## 1. Audit verdict

| Decision | Verdict |
|---|---|
| **Overall audit** | **`PASS`** |
| **Final Plan-A push readiness** | **`READY`** |
| Targeted closures | **4/4 CLOSED** |
| Remaining findings | **None** |
| Additional GPU experiments required | None |

All four outstanding v3 amendments are closed. No regression was detected within the prescribed v4 scope.

**Execution isolation.** Verified branch `explore/semcom-lead-20261227`, HEAD `e7c6d0447551856fe5be0eebc5a41a2ac2424b5e`. Used frozen Python 3.10.12 with `-I -B`, `CUDA_VISIBLE_DEVICES=""` and in-memory verification. No files were modified, no GPU was used, and no sealed data was accessed.

## 2. Four-item closure table

File references are relative to `rounds/R56/`.

| Key | File |
|---|---|
| A | `summary/ADVISOR_DECISION_REPORT_R54_R56_zh.md` |
| O | `paper/PAPER_OUTLINE_AND_ABSTRACT_en.md` |
| M | `paper/CLAIM_EVIDENCE_MATRIX.md` |
| L | `literature/R56_lit_novelty_distinction.md` |
| S | `summary/R56_summary_zh.md` |
| F | `paper/reproduce_paper_figures.py` |

| Finding | Status | Independent verification |
|---|---|---|
| **P0-v2-01A** | **CLOSED** | **A:15,19 · O:44 · M:12 · L:15.** Both \(u_0=0\) and \(a/2=u_{[1]}/2>10^{-12}\) restored. The additional normalization domain \(u_1>10^{-12}\) remains explicit. The v3 zero-slope counterexample is excluded. |
| **P0-v2-01B** | **CLOSED** | **O:45 · A:20 · M:12 · L:15,40.** Physical-width positivity explicitly requires both \(K>0\) and \(2U>3c\). The general derivative retains \(\operatorname{sgn}(K)\), with separate left/right treatment at \(K=0\). |
| **P2-v2-01 & P2-v2-02** | **CLOSED** | **O:4,65 · M:4,13,22,29 · L:15,41 · A:23,53 · S:12.** All 16 residual-bound occurrences are strictly outward-rounded. All seven displayed breakpoint intervals strictly contain all four R44 endpoints. |
| **Minor figure-map clarification** | **CLOSED** | **O:78 · O:46 · M:13 · F:109–122.** Full/D/E cover 20 horizons. Six covers \(H=1..16\), the separate R44 \(H=32\) point and the local-CLT asymptotic limit. Actual plotted coordinates agree. |

### Independent numerical verification

| Quantity | Recorded discrepancy | Revised upper bound | Result |
|---|---:|---:|---|
| R50 paired contrasts | 5.551115123125783e−17 | 5.56e−17 | PASS |
| R44 stationary/HMM utility | 2.220446049250313e−15 | 2.23e−15 | PASS |
| R44 break-even \(\rho^*\) | 3.4416913763379853e−15 | 3.45e−15 | PASS |
| R44 ratios | 4.480305015874819e−13 | 4.49e−13 | PASS |
| R43 R26-export curvature | 1.91298e−10 | 1.92e−10 | PASS |

Historical evidence verified against `R50_audit_V1_codex.md:71,76`, `R44_audit_C1_codex.md:72,78–79,85,94` and `R43_audit_C1_codex.md:85–99`.

The breakpoint interval \([0.9261,0.9834]\) strictly contains every recorded value in `R44_audit_C1_codex.md:508–511`.

| Level | Exact recorded \(\rho^*\) | Result |
|---|---:|---|
| L1 | 0.9261114798098774 | PASS |
| L2 | 0.9567692742666011 | PASS |
| L3 | 0.9434028068333430 | PASS |
| M1 | 0.9833899559195144 | PASS |

Exact rational checks independently passed **2,187 asymmetric geometries**, **605 constrained derivative cases**, including 13 sign crossings, and all four auxiliary-slope boundary tests.

## 3. Regression and hygiene checks

### Figure integrity

The unmodified reproduction script was executed with both figure outputs redirected to memory and filesystem writes blocked.

| Verification | Result |
|---|---|
| Reproduction script unchanged since v3 | PASS |
| Archived PNG SHA-256 matches v3 | PASS |
| PNG byte-for-byte reproduction | PASS — 998,139 bytes |
| PNG dimensions | 4500 × 2970 |
| PDF decompressed page content | PASS — 55,096 bytes |
| PDF stream parity | **15/15 PASS** |
| PDF excluding creation-date metadata | Byte-identical |
| Figure-map horizon coverage | PASS |
| Repository-relative console paths | PASS |

The script and both archived figures retain modification and change timestamps preceding the v3 audit prompt. The v3 report recorded a SHA-256 digest for the PNG only. Script and PDF continuity was therefore verified through timestamps, source inspection and independent reproduction.

### Markdown and publication hygiene

| Deliverable | Tables | Data rows | Malformed rows |
|---|---:|---:|---:|
| L | 2 | 14 | 0 |
| O | 1 | 5 | 0 |
| M | 1 | 12 | 0 |
| A | 1 | 8 | 0 |
| S | 0 | 0 | 0 |
| **Total** | **5** | **39** | **0** |

- **0** discarded Markdown table cells.
- **12/12** relative links and images resolve across ten distinct destinations, including the newly referenced v3 audit.
- **0** private-path leaks across all six deliverables, figure metadata and decompressed PDF streams.

## 4. Final disposition

| Dimension | Disposition |
|---|---|
| Auxiliary-slope and normalization domain | PASS |
| Signed and physical-width derivative scope | PASS |
| Historical numerical precision guarantees | PASS |
| Breakpoint interval containment | PASS |
| Figure-map consistency | PASS |
| Figure integrity and reproduction | PASS |
| Markdown, links and private-path hygiene | PASS |
| Previously verified v3 scientific baseline | UPHELD |
| R55 empirical adjudication | `BOTH_BACKBONES_CONFIRMED` |
| GPU ledger | 17.5874 / 60.0000 GPU-min |
| Remaining authorization | 42.4126 GPU-min |
| Documentary holdout custody | PRESERVED |
| **Overall R56-PAPER-v4** | **`PASS`** |
| **Final Plan-A push readiness** | **`READY`** |

**Remaining findings: None.**

**Final recommendation:** Clear the reviewed Round 56 paper package for Plan-A publication. No further scientific amendments, figure regeneration, confirmation access or GPU expenditure are required.

**Independent read-only audit complete. No files were changed, committed or pushed.**