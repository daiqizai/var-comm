# R56-AUDIT-PAPER-v2 — Independent Scientific & Numerical Re-Audit

**Round 56 · Instance C · 2026-12-30 · Read-only · 0.0 GPU-min**

## 1. Audit verdict

| Decision | Verdict |
|---|---|
| **Overall audit** | **`INVALID_BUG_FOUND`** |
| **Final Plan-A push readiness** | **`BLOCKED`** |
| R55 blind-confirmation adjudication | `BOTH_BACKBONES_CONFIRMED` — upheld |
| Prior v1 findings | **14 CLOSED / 4 OPEN** |
| Additional GPU experiments required | **None** |

The v2 revision corrects most of the original manuscript defects. Independent recomputation confirms the primary discovery, all eight secondary mechanism tests, the finite-history numerical results, and the principal engineering comparisons.

**Two publication-blocking mathematical defects remain.** The unrestricted curvature normalization and unsigned-width derivative are invalid under the stated assumptions. The literature review also introduces a factor-of-two inconsistency in its explanation of binary experiment value.

Additional corrections are needed for the engineering applicability statement, common-weight interpretation, and numerical precision guarantees.

These defects can be resolved through manuscript and figure revisions using existing evidence. No retraining, recalibration, confirmation re-execution, or additional holdout access is required.

### Audit execution and isolation

| Item | Verified |
|---|---|
| Branch | `explore/semcom-lead-20261227` |
| Local HEAD | `e7c6d0447551856fe5be0eebc5a41a2ac2424b5e` |
| Interpreter | Specified frozen Python 3.10.12, `-I -B` |
| CUDA visibility | Empty |
| GPU consumption | **0.0 GPU-min** |
| Repository files created, modified, or deleted | **0** |
| Sealed images or holdout manifests accessed | **0** |
| Commit or push performed | **None** |

The figure script was evaluated with its output redirected to memory and filesystem writes prohibited. Numerical reconstruction used the permitted archived CSV, JSON, NPZ, source, and audit records.

---

## 2. Closure matrix for all prior v1 findings

### File-reference key

All abbreviations below resolve relative to `rounds/R56/`.

| Key | File |
|---|---|
| **L** | `literature/R56_lit_novelty_distinction.md` |
| **O** | `paper/PAPER_OUTLINE_AND_ABSTRACT_en.md` |
| **M** | `paper/CLAIM_EVIDENCE_MATRIX.md` |
| **A** | `summary/ADVISOR_DECISION_REPORT_R54_R56_zh.md` |
| **S** | `summary/R56_summary_zh.md` |
| **F** | `paper/reproduce_paper_figures.py` |

The eight P2 identifiers follow the original audit's table order.

### P0 — Mathematical validity

| ID | Status | Exact v2 verification and assessment |
|---|---|---|
| **P0-01** | **CLOSED** | **L:15,24 · O:18,26,40 · M:12 · A:15,45 · S:17.** Both laws have singleton probability `1/2`, joint pair probability `3/8`, and positive pair correlation. Independently verified from both probability vectors. |
| **P0-02** | **CLOSED** | **L:15,40 · O:10,12,18,29,41,46 · M:13 · A:15,19,45,61 · S:9,21 · F:117–122,128–139.** Exact sufficiency is assigned to `(D,E)` or Full LLR. D is identified as lossy, with correct bit counts, retention values, and short-horizon disadvantage. |
| **P0-03** | **OPEN** | **L:15 · O:18,28,44–45 · M:12 · A:15,19–20.** The missing asymmetric factor, auxiliary index, signed/unsigned distinction, and constrained iso-`u3` conditions were restored. However, the registered domain of `κ3` remains missing, and O:45 applies the signed derivative to physical width without requiring positive K. See §4.1. |

### P1 — Scientific interpretation and reporting

| ID | Status | Exact v2 verification and assessment |
|---|---|---|
| **P1-01** | **CLOSED** | **A:29,38.** R54 pooled DEV `10.00/9.55`, R53 OOF `11.32/10.39`, and R55 confirmation `12.21/10.62` are correctly distinguished. All six values reproduce. |
| **P1-02** | **CLOSED** | **L:15 · O:18,29,46,78,82 · M:13 · A:19,45 · F:109–139.** Correct 20-horizon grid, Six coverage, H=9 restricted peak, H=10→11 increase, and asymptotic limit. |
| **P1-03** | **OPEN** | **L:15,41 · O:65 · M:22,29–31 · A:23,49 · F:267–272.** Required baseline numbers and most qualifications were restored. M:29 extends zero-correlation gain magnitudes across the entire favorable correlation interval. A:49 still asserts a necessary condition for positive net utility unsupported by R44. |
| **P1-04** | **OPEN** | **L:3–4,14,24,26,28,31–34,49–51 · O:34–36 · A:18 · S:17–18.** Publication dates, preliminary-version distinctions, Wang's non-strict inequality, and license classifications pass. The van Rooyen normalization remains mathematically inconsistent. |
| **P1-05** | **CLOSED** | **L:16,42–43 · O:58–61,66 · M:16–18,21,32–35 · A:22,47,51.** Correct singleton bound, descriptive log shares, DEV recognition qualification, common-weight CI distinction, point-estimate reversal, and exact negative-tail sets. A separate new static-comparator wording defect remains at O:61. |
| **P1-06** | **CLOSED** | **L:12–16,22–34 · O:76–82 · M:10–23 · A:29–38 · S:1–37.** Automated source-level and Markdown-renderer checks found zero malformed table rows or discarded cells. |
| **P1-07** | **CLOSED** | **O:51 · M:36.** Correctly describes the synthetic DEV aggregation-order regression. Independent reconstruction gives `−0.003085987111` and `+0.003085987111`, with zero frozen-policy drift. No formal adjudication reversal is claimed. |

### P2 — Precision and documentary accuracy

| ID | Status | Exact v2 verification and assessment |
|---|---|---|
| **P2-01** | **CLOSED** | **M:23 · A:53.** Direct R52 M2−M1 bootstrap reproduces `−0.01632 [−0.02152, −0.01115]`. Four-decimal interval is also correct. |
| **P2-02** | **CLOSED** | **O:4 · M:4.** The original blanket zero-error assertion covering R43/R44 was removed. The replacement bound has a separate defect under P2-03. |
| **P2-03** | **OPEN** | **O:4 · M:4,13,22.** `≤2.23e−15` correctly bounds the selected R44 utility residual of `2.220446049250313e−15`. It does not bound every audited R43/R44 quantity. See §4.3. |
| **P2-04** | **CLOSED** | **M:14,19–20 · O:53,61–62.** Correct D-retention denominator and threshold, Bonferroni family-coverage interpretation, and conditional Markov intervals. |
| **P2-05** | **CLOSED** | **M:20.** Mean dwell of 10 blocks is explicitly specific to `ρ_stay=0.90`, with longer dwell at higher tested probabilities. |
| **P2-06** | **CLOSED** | **F:52–103,267–271.** Direct R44 CSV ingestion is implemented. The two absent state-scaling rows use full-precision audit references that independently reproduce. |
| **P2-07** | **CLOSED** | **A:4,8,59 · S:4,9,31,36–37.** Custody is identified as record-based. Final synchronization and completion remain explicitly pending. |
| **P2-08** | **CLOSED** | **L:3 · S:16.** The `≥3.5 s` pacing statement is correctly labeled an execution attestation. |

**Original-finding closure totals**

| Severity | Closed | Open |
|---|---:|---:|
| P0 | 2 | 1 |
| P1 | 5 | 2 |
| P2 | 7 | 1 |
| **Total** | **14** | **4** |

---

## 3. Regression and consistency checks

### 3.1 Independent numerical coverage

| Audit component | Independently verified | Result |
|---|---:|---|
| R53 v2 horizon table | 20 horizons, 284 numeric fields including H | PASS |
| R44 state-identification table | 67 rows | PASS |
| R44 H=32 Six enumeration | 8,656,417 reachable classes | PASS |
| R53 switching geometries | 231 valid, 9 correctly rejected | PASS |
| R53 exact rational gain identities | 8,547 | PASS |
| R54 frozen decisions | 19,509,100, covering 300 bitmap hashes | PASS |
| R54 synthetic Gate-C regression | Both sign-flip cases and frozen drift | PASS |
| R55 derived object utilities | 8,000 | PASS |
| R55 Table A / Table B | 828 / 419 numeric cells | PASS |
| R55 complete common-weight grid | 3,716 numeric cells | PASS |
| R55 BSC / Markov | 350 / 480 numeric cells | PASS |
| R55 primary / secondary tests | 2 / 8 | PASS |
| R52 per-SNR statistical fields | 240 | PASS |
| R56 figure panels | All four | Numerical PASS |

The independent calculation used alternative arithmetic ordering where practical. Maximum discrepancies were `8.88e−16` across derived R55 object utilities, `4.05e−13` or less across the CSV reconstructions, and `1.09e−19` or less across the R52 statistical fields.

These are immaterial floating-point differences. No endpoint decision changed.

### 3.2 Matched-moment erasure laws

Independently multiplying the two eight-mask probability vectors by the six first- and second-order indicator vectors gives

\[
\mathbb E_E[T]=\mathbb E_O[T]
=(1/2,1/2,1/2,3/8,3/8,3/8).
\]

Consequently,

\[
\operatorname{Cov}(X_i,X_j)=\frac18,
\qquad
\operatorname{Corr}(X_i,X_j)=\frac12.
\]

The triple-arrival probabilities are `9/32` and `11/32`.

**P0-01 is fully resolved.**

### 3.3 Finite-history retention and asymptotic limit

Independent integer enumeration gives the following results.

| H | Full TV | D TV | D / Full | Six TV |
|---:|---:|---:|---:|---:|
| 4 | 0.487305 | 0.452133 | 92.78% | 0.480713 |
| 8 | 0.650116 | 0.621395 | 95.58% | 0.568113 |
| 16 | 0.814643 | 0.794166 | **97.49%** | 0.563393 |
| 32 | 0.939041 | 0.928584 | **98.89%** | 0.537876 |
| 64 | 0.991953 | 0.989507 | **99.75%** | — |

Additional verified quantities:

- Six exceeds D at exactly `H=1..5` among the enumerated horizons.
- Six reaches its maximum on `1..16` at H=9, with TV `0.575186802436`.
- Six TV increases from `0.573199976811` at H=10 to `0.574671728328` at H=11.
- H=32 Six accuracy equals `0.7689378405142422`.
- Independent deterministic Gaussian QDA integration gives accuracy `0.7574503867540425`, corresponding to asymptotic TV `0.514900773508085`.
- D requires `6/7/8` bits at `H=16/32/64`.
- Full has 289 reduced likelihood-ratio states at H=16, requiring nine bits.

The likelihood-ratio identity

\[
\log\frac{P_O(\mathcal H)}{P_E(\mathcal H)}
=D\log3+E\log(11/9)
\]

confirms the stated sufficiency of `(D,E)`.

**P0-02 and P1-02 are fully resolved.**

### 3.4 Frozen policy and confirmation reconstruction

All 300 independently reconstructed bitmap SHA-256 digests match the R54 public manifest. The archived fractional action rates also match.

The distinct one-bit break-even estimates are:

| Evidence stage | VGGT-L | DINOv2-B |
|---|---:|---:|
| R53 OOF | 11.315778 | 10.386055 |
| R54 pooled frozen DEV | 9.997090 | 9.546328 |
| R55 blind confirmation | 12.208617 | 10.619973 |

Units are mnat per feedback bit.

Evidence includes R53 `v2/r53_c1_v2_horizon_rx_synthesis.csv:51,106`, R54 `frozen_bundle_public_manifest_v2.json:2118–2140,4613–4635`, and R55 `table_b_dev_midpoint.csv:5,10`.

#### Primary endpoints

Independent reconstruction used 20,000 paired object bootstrap draws and exact integer evaluation of 100,000 sampled sign flips.

| Endpoint | Mean, nat | 95% CI | 97.5% CI | Holm-2 p | Positive |
|---|---:|---|---|---:|---:|
| E1 VGGT-L | 0.002347854241 | [0.001618593, 0.003097595] | [0.001515937, 0.003205566] | 2/100001 | 75/100 |
| E2 DINOv2-B | 0.002006865777 | [0.000882483, 0.003166844] | [0.000726149, 0.003326118] | 37/100001 | 61/100 |

Both endpoints exceed their registered MMEs. Both individual 97.5% lower confidence bounds also exceed the corresponding MMEs.

The shared-cohort Pearson correlation is `0.453518881255`. Fourteen objects have negative contrasts on both backbones.

**Joint adjudication remains `BOTH_BACKBONES_CONFIRMED`.**

#### Secondary mechanism family

The nonlinear tests were independently reconstructed using unsigned physical widths, 20,000 bootstrap draws, and 20,000 paired swaps.

| Diagnostic | VGGT-L estimate [95% CI] | Holm-4 p | DINOv2-B estimate [95% CI] | Holm-4 p |
|---|---|---:|---|---:|
| M1 ΔK | +0.5840 [0.4050, 0.7669] | 0.000040 | +0.4742 [0.2151, 0.7399] | 0.000580 |
| M2 Δwidth | +0.0313 [0.0217, 0.0526] | 0.000100 | +0.0553 [0.0322, 0.0893] | 0.000200 |
| M3 Δmidpoint | −0.1360 [−0.2380, −0.0926] | 0.000100 | −0.1900 [−0.3702, −0.1125] | 0.000200 |
| M4 Δ(Full−Static) | +0.01081 [0.00595, 0.01574] | 0.000090 | +0.01493 [0.00323, 0.02729] | 0.008170 |

All **8/8 secondary tests pass**.

Valid nonlinear bootstrap draws reproduce at `20,000/20,000` and `19,999/20,000`. Among valid QG draws, 21 VGGT and 969 DINO cases have negative K.

This last observation directly supports the requirement to distinguish signed and unsigned widths.

### 3.5 Recognition, decomposition, and negative tails

| Diagnostic | VGGT-L | DINOv2-B |
|---|---:|---:|
| Blind K ratio, LA/QG | 6.162294 | 4.342657 |
| Auxiliary singleton ratio | 4.271786 | 1.829977 |
| Width ratio | 1.442557 | 2.373067 |
| Singleton descriptive log share | 79.9% | 41.2% |
| Width descriptive log share | 20.1% | 58.8% |
| Absolute QG−FA singleton difference | 2.6820004162e−8 | 3.3269216826e−9 |
| Negative LA−QG contrasts | 25 | 39 |
| Of these, LA `u3<0` | 18 | 23 |
| Of these, LA `u3≥0` | 7 | 16 |
| Of these, LA Full−Six positive | 7 | 22 |
| LA Full−Six negative across all objects | 26 | 24 |

The two VGGT groups of seven overlap in exactly five objects.

The DINO exploratory paired recognition difference reproduces at `+10.4375 pp`, with 95% CI `[+3.5625,+17.5417] pp`. The paired `Δu3` estimate reproduces at `+0.224559`, with CI `[−0.153466,+0.611667]`.

The example object 893 reproduces at LA `+1.862338 mnat` versus QG `+8.385669 mnat`.

The descriptive decomposition and recognition qualifications in v2 are supported.

### 3.6 Engineering baselines and feedback costs

| R44 comparison | Independent result | Assessment |
|---|---:|---|
| L3 interleaving, ρ=0 | +297.060074 mnat | PASS |
| Ratio to one-block Full gain | 27.662994× | PASS |
| L3 break-even ρ* | 0.943402807 | PASS |
| L3 interleaving, ρ=0.95 | −1.251726 mnat | PASS |
| L3 RS31 PCA256 FP32 | +105.001374 mnat | PASS |
| L3 INT8-AAB counterfactual | +311.939317 mnat | PASS |
| L1 RS31 PCA256 FP32 | +3.537319 [−30.485862,+35.753095] mnat | Inconclusive |
| Maximum INT8-AAB, L2–M1 | +377.756252 mnat | PASS |
| INT8-AAB, L1 | +387.204420 mnat | PASS |
| L3 D+Rep5, joint stress d=2 | 0 | PASS |
| L3 Full+Rep5, joint stress d=2 | +0.175767 mnat | PASS |
| L3 Full+Rep5, joint stress d=4 | 0 | PASS |

The observed R55 net utilities at `c=1 mnat/bit` also reproduce.

| Receiver | 1-bit action | 6-bit D | 9-bit Full |
|---|---:|---:|---:|
| VGGT LA | +11.21 | +5.79 | +3.21 |
| DINO LA | +9.62 | +4.26 | +1.62 |

D retention at the frozen DEV midpoint is `96.57%/96.61%`.

The BSC and Markov results reproduce across all archived stress rows, including the four independently replayed conditional Markov trajectories. The QG intervals crossing zero support insufficient evidence of positive gain.

### 3.7 Figure script and regenerated artifacts

**Execution result — PASS, with presentation amendments.**

Both artifacts exist and postdate the script.

| Artifact | Size | Modification time, UTC |
|---|---:|---|
| `reproduce_paper_figures.py` | 15,162 bytes | 03:59:38.319 |
| `fig_R56_paper_summary.png` | 998,494 bytes | 03:59:46.423 |
| `fig_R56_paper_summary.pdf` | 51,231 bytes | 03:59:47.335 |

The in-memory render reproduced the archived **4500 × 2970 PNG byte for byte**. The PDF matched after excluding its automatically generated creation-date metadata. The decompressed PDF page-content stream matched exactly.

#### R44 ingestion verification

| Script location | Actual behavior | Result |
|---|---|---|
| F:52–59 | Reads R53 horizon CSV, three R44 CSVs, R54 public manifest, R55 summary, Table B and NPZ | PASS |
| F:63–69 | No infinite-horizon row exists. Uses audited `0.7574503867540424` | PASS |
| F:71–74 | No H=32 Six row exists. Uses audited `0.7689378405142422` | PASS |
| F:77–92 | Extracts L3 static, interleaving, PCA256 and INT8 counterfactual values directly | PASS |
| F:94–103 | Interpolates the crossing on the same AAB_101 branch | PASS |
| F:295 | Printed numerical values match recomputation | PASS |

The fallback values are supported by `rounds/R44/reviews/R44_audit_C1_codex.md:170–176,239–245` and independent enumeration/integration.

#### Panel verification

| Panel | Assessment |
|---|---|
| **(a)** | Correct 20-point grid, Full/D/E/Six curves, D bit counts, peak annotation, and asymptotic limit. |
| **(b)** | All 12 DEV/confirmation bands and six displayed K/width annotations reproduce. LA and QG bands are disjoint for each backbone and split. |
| **(c)** | All 200 contrasts, means, confidence intervals, MMEs, p-values and sign counts reproduce. One high DINO point is partially obscured by its annotation. |
| **(d)** | All eight net bars and printed R44 numerical annotations reproduce. The INT8 counterfactual and practical-niche wording should be made more explicit. |

### 3.8 Markdown, link, and private-path checks

I checked table delimiters independently and parsed the documents with a Markdown renderer supporting tables.

| File | Tables | Data rows | Expected columns | Broken rows |
|---|---:|---:|---|---:|
| Literature | 2 | 14 | 5, 5 | 0 |
| Outline | 1 | 5 | 3 | 0 |
| Evidence matrix | 1 | 12 | 7 | 0 |
| Advisor report | 1 | 8 | 6 | 0 |
| Round summary | 0 | 0 | — | 0 |
| **Total** | **5** | **39** | | **0** |

Additional results:

- **10/10** relative Markdown-link and image occurrences resolve, covering nine distinct destinations.
- **0** malformed table delimiters.
- **0** silently discarded table cells.
- **0** occurrences of the five prohibited private-path strings across the six source deliverables.
- **0** occurrences detected in the archived PNG/PDF byte streams.
- **23** external URL occurrences in the literature file.
- **12/12** distinct cited arXiv identifiers supported by the archived search records.

The script's runtime console output includes absolute output paths. This is a separate publication-hygiene issue if console logs are distributed.

### 3.9 Literature record verification

All four R56 search JSON records report successful execution, with `10/4/10/10` returned records respectively. Combined examination of the 16 R43/R51/R53/R56 search files supports every cited arXiv identifier.

| Reference | Verification |
|---|---|
| Wang, Xie & Zhang | IEEE submission and preliminary GLOBECOM acceptance correctly distinguished. Theorem 1 permits equality. [Original paper](https://arxiv.org/html/2612.23055v1) |
| Bo, Tao & Niu | Preliminary ICC Workshop 2025 status verified. [Original paper](https://arxiv.org/html/2506.07391v1) |
| Jacoby & Zamir | Initial submission 2024-05-02, v4 dated 2025-01-18, ISIT 2024 publication verified. [arXiv record](https://arxiv.org/abs/2405.01172), [conference record](https://cris.iucc.ac.il/en/publications/frame-codes-for-the-block-erasure-channel/) |
| Ahmed & Wagner | IEEE TIT 58(3), 1328–1344, 2012, DOI `10.1109/TIT.2011.2177749`. [Bibliographic record](https://dblp1.uni-trier.de/rec/journals/tit/AhmedW12.html) |
| van Rooyen | Identity and October 2026 submission date verified. R56's normalization explanation requires correction. [Original §4.1](https://arxiv.org/html/2611.00510v1) |
| Tarimo et al. | WCL acceptance and Nakagami fading model supported. Explicit cross-UAV fading independence is not established by the cited text. [Original paper](https://arxiv.org/html/2612.28386v1) |

The corrected **four CC BY 4.0 / eight perpetual non-exclusive** license assignments at L:50–51 agree with the official arXiv license records checked.

The local search JSONs do not themselves contain complete license evidence or request timestamps. Official records were therefore used to supplement the local bibliographic checks. The pacing statement remains an execution attestation.

### 3.10 GPU budget and holdout custody

| Ledger item | Verified GPU-min |
|---|---:|
| Previous window | 359.9268 / 360.0000 |
| Previous remaining | 0.0732 |
| R54 DEV freeze | 12.4599 |
| R54 rehearsal | 3.4018 |
| R54 total | 15.8617 |
| R55 blind confirmation | 1.7257 |
| R56 audit | 0.0000 |
| **Supplementary consumed** | **17.5874 / 60.0000** |
| **Supplementary remaining** | **42.4126** |
| Remaining percentage | **70.6877%** |

The R55 receipt records `COMPLETED`, lock acquired, `103.54 s`, `2.372 GiB` peak VRAM, and no error. Its bundle SHA matches the R54 public manifest, GO-v7 authorization, and R55 summary.

| Custody item | Recorded status |
|---|---|
| ALOI-BIFURC-CONFIRM, ranks 201–300 | 1/1 consumed and permanently locked |
| Legacy ALOI-CONFIRM, ranks 101–200 | 0/1 sealed |
| COCO confirmation | 0/128 sealed |
| Historical holdouts | 18/18 recorded sealed |

Evidence includes:

- `QUEUE.json:7515–7540,7569–7588`
- `DATASETS.csv:130,145,163–165`
- R55 `run_receipt.json:2–12`
- R55 `summary.json:2–21,40–41`
- R55 `REPORT.md:15`
- `rounds/R55/reviews/R55_audit_confirm_codex.md:42–57`

**GPU ledger — PASS. Documentary custody — PASS.**

Historical physical non-access cannot be independently established from these records alone. No sealed-data inspection was performed.

---

## 4. Remaining findings

### 4.1 P0 — Publication-blocking mathematical defects

#### P0-v2-01. Arbitrary-utility normalization and unsigned derivative remain invalid

**Locations:** L:15, O:18,28,44–45, M:12, A:15,19–20.

The restored pair-aligned geometry is correct:

\[
K=a-2b+c,\qquad
W_{\rm signed}=\frac K{8a},\qquad
W=\frac{|K|}{8a}.
\]

However, three issues remain.

**A. The registered curvature normalization requires an additional domain condition.**

R54 `bifurc_core.py:243–253` returns undefined normalized curvature whenever mean singleton utility \(u_1\le10^{-12}\).

Positive auxiliary singleton \(a=u_{[1]}\) does not guarantee positive mean singleton utility.

Consider the valid asymmetric utility vector

\[
u=(0,1,-1,0,0,0,0,1).
\]

It yields

\[
a=1,\quad u_1=0,\quad K=1,\quad
W_{\rm signed}=W=\frac18.
\]

The switching width exists, while \(\kappa_3=K/u_1\) is undefined.

The unrestricted identity involving \(\kappa_3\) therefore remains false as stated.

**Required correction:** Retain the arbitrary-utility theorem in terms of \(K\) and \(a\). Introduce the normalized representation only under the registered additional condition \(u_1>10^{-12}\).

**B. O:45 differentiates unsigned width using the signed-width formula.**

Under the constrained relation \(b=U-a-c\),

\[
K=3a-2U+3c.
\]

The correct derivative is

\[
\frac{\partial W_{\rm signed}}{\partial a}
=\frac{2U-3c}{8a^2}.
\]

For physical width,

\[
\frac{\partial W}{\partial a}
=\operatorname{sgn}(K)\frac{2U-3c}{8a^2},
\qquad K\ne0.
\]

A counterexample satisfying the stated iso-utility assumptions is

\[
U=1,\qquad c=0,\qquad a=b=\tfrac12.
\]

Then \(K=-1/2\). The manuscript predicts derivative `+1`, whereas the physical-width derivative is `−1`.

The derivative also requires separate treatment at a nontrivial sign crossing.

**Required correction:** Use \(W_{\rm signed}\) consistently in the derivative theorem. Require \(K>0\) for the positive physical-width specialization.

**C. M:12 ambiguously includes K among zero-homogeneous quantities.**

Under positive utility scaling,

\[
K(\alpha u)=\alpha K(u),\qquad
W(\alpha u)=W(u).
\]

K is degree one. Width and midpoint are degree zero.

The off-midpoint likelihood-ratio threshold at O:44 should also be restricted to nondegenerate opposing-action regions, with its midpoint and boundary cases explicitly separated.

**Impact:** The empirical R55 estimates remain valid. The arbitrary-utility theorem requires amendment before publication.

---

#### P0-v2-02. Factor-of-two regression in the classical experiment-value explanation

**Locations:** L:4,14,26,40 and O:34.

L:4 and L:14 correctly establish the centered gain under the standard total-variation convention

\[
\mathrm{TV}(P,Q)=\frac12\sum_x|P(x)-Q(x)|.
\]

L:26 then states that the equal-prior unit-loss Bayes risk improvement equals TV.

The correct calculation is

\[
R_{\rm trivial}=\frac12,\qquad
R_{\rm experiment}=\frac{1-\mathrm{TV}(P,Q)}2,
\]

hence

\[
\boxed{R_{\rm trivial}-R_{\rm experiment}
=\frac12\mathrm{TV}(P,Q)}.
\]

For disjoint distributions, the manuscript's L:26 expression implies a unit-loss improvement of `1`, exceeding the entire trivial risk of `1/2`.

The cited [van Rooyen §4.1](https://arxiv.org/html/2611.00510v1) contains a normalization ambiguity between its displayed maximization and its subsequent divergence notation. R56 should explicitly derive its convention.

The R56 application-specific result remains correct:

\[
\Delta=\frac{|K|}{32}
\quad\Longrightarrow\quad
G^*=\frac{\Delta}{2}\mathrm{TV}
=\frac{|K|}{64}\mathrm{TV}.
\]

**Required correction:** Replace L:26 with the standard equal-prior unit-loss risk reduction and distinguish the source's notation from R56's convention throughout L:4 and O:34.

---

### 4.2 P1 — Material scientific and interpretation defects

#### P1-v2-01. Engineering dominance still exceeds the tested evidence

**Locations:** L:15,41, M:22,29, A:23,49, F:267–272.

M:29 reports `19.9×–59.2×` and `+151 to +619 mnat` whenever residual correlation falls below the respective break-even point.

Those magnitudes apply at **ρ=0**.

The R44 interleaving CSV directly supplies counterexamples.

| Configuration | Interleaving advantage over Full |
|---|---:|
| L3, ρ=0 | +297.060 mnat |
| L3, ρ=0.90 | +8.235 mnat |
| L3, ρ=0.95 | −1.252 mnat |
| M1, ρ=0.98 | +0.522 mnat |

The L3 `ρ=0.90` and M1 `ρ=0.98` cases are both below their respective break-even points.

Furthermore, A:49 states that positive net utility requires strict single-block latency and unavailable camera cooperation. R44 establishes comparative gross-utility disadvantages when alternative schemes are feasible. It does not establish that the feedback scheme's own net utility becomes nonpositive.

R44 `REPORT.md:204` expressly withdraws universal necessary-and-sufficient engineering conditions.

**Required corrections**

- Attach the numerical gain range specifically to `ρ=0`.
- Describe positive comparative advantage below each estimated crossing without extending the zero-correlation magnitudes.
- Replace the necessary-condition claim concerning positive net utility with an empirical statement about competitiveness under the tested budgets.
- Preserve the L1 inconclusive RS31 result and the analytical status of INT8-AAB.

#### P1-v2-02. Common-weight static-comparator interpretation is inaccurate

**Locations:** O:61 and M:18.

The revised CI-positive comparisons are correct. The subsequent statement that static beats adaptive is insufficiently qualified.

At `w=0.34`, the actual QG comparisons are:

| Contrast, mnat | VGGT-L | DINOv2-B |
|---|---:|---:|
| Full − Static(dev) | +0.456 | +6.966 |
| Full − BestFixedEval* | +0.456 | −4.040 |
| Full − Six | +0.240 | +1.393 |
| Full − MargRand | +1.317 | +1.791 |

Both retrospective best-fixed intervals cross zero. Only the DINO retrospective best-fixed point estimate favors the fixed action.

Evidence is R55 `table_a_common_weight.csv:11,21` and `REPORT.md:141`.

**Required correction:** State that neither backbone establishes significant superiority over retrospective BestFixedEval*, while the specified exploratory Full−MargRand and Full−Six contrasts remain CI-positive.

At `w=0.20`, likewise retain the qualification that LA is the only receiver with positive lower confidence bounds on both backbones.

#### P1-v2-03. Literature comparison still infers stronger channel assumptions than documented

**Locations:** L:14,16,24,28 and S:17.

Three qualifications remain:

1. Wang's Theorem 1 permits equality of both the convex-utility comparison and the variance bound. The prose should describe potentially different second moments, with strict separation under additional conditions. [Theorem 1](https://arxiv.org/html/2612.23055v1)
2. Tarimo's model specifies per-UAV path loss and Nakagami fading. The cited channel description does not establish zero inter-UAV erasure correlation. Absence of a correlated-erasure analysis cannot establish zero correlation. [Channel model](https://arxiv.org/html/2612.28386v1)
3. Bo's dedicated independent AWGN links should be distinguished from fading-channel models in the collective description at L:16. [System model](https://arxiv.org/html/2506.07391v1)

These changes preserve the intended novelty distinction.

---

### 4.3 P2 — Precision, documentary, and presentation defects

#### P2-v2-01. Replacement residual bound is still too broad

**Locations:** O:4, M:4,13,22.

The historical R44 audit gives several distinct maximum absolute differences.

| Quantity | Recorded discrepancy | Audit location |
|---|---:|---|
| Stationary utility | 2.220446e−15 | R44 audit:72 |
| HMM replay utility | 2.220446e−15 | R44 audit:85 |
| Fraction of Full | 4.480305e−13 | R44 audit:78 |
| Fraction of Oracle | 2.376155e−13 | R44 audit:79 |
| Break-even ρ* | 3.441691e−15 | R44 audit:94 |

The R43 audit also records an original R26-export comparison residual of `1.91298e−10` for normalized curvature at `R43_audit_C1_codex.md:85–101`.

**Required correction:** Restrict `≤2.23e−15` to the specified principal utility comparisons and give the historical reference/ratio checks separate precision descriptions.

The numerical conclusions remain unchanged.

#### P2-v2-02. Additional blanket zero-error wording

**Locations:** A:53,63.

The summary describes R50–R52 as uniformly zero-error.

`rounds/R50/reviews/R50_audit_V1_codex.md:71,76` explicitly records

\[
\mathrm{max\_abs\_err}=5.551115123125783\times10^{-17}.
\]

Use numerical agreement within the recorded audit precision.

Similarly, R55's existing `1.3552527156068805e−20` Holm-4 rounding note should remain visible wherever exact rational parity is discussed.

#### P2-v2-03. Figure presentation and traceability

**Locations:** F:62–73,207–210,267–275,295.

- The DINO annotation partially obscures the largest positive object contrast, `+24.205071 mnat`. This was confirmed by checking the rendered annotation bounding box against the plotted coordinates.
- Expand `INT8 CF` to `analytical INT8-AAB counterfactual` in Panel (d).
- Identify the precise R44 audit source for the H=32 Six constant. R44 `REPORT.md:52` contains a rounded presentation, while the full-precision value appears in `R44_audit_C1_codex.md:173`.
- Print repository-relative artifact paths if reproduction logs may accompany publication.

The archived figure data remain numerically correct.

#### P2-v2-04. Distinguish bitmap counts from decision counts

**Locations:** L:16, M:14, S:9.

The independently reconstructed R54 allocation is

\[
100\text{ receiver-weight settings}
\times(289+194769+33)
=19,509,100
\]

individual binary decisions, serialized into **300 bitmaps**.

Use “19,509,100 frozen decisions across 300 bitmaps” consistently.

---

## 5. Final disposition

| Dimension | Final assessment |
|---|---|
| Matched first- and second-order moments | **PASS** |
| Exact `(D,E)` sufficiency | **PASS** |
| Lossy D finite-history retention | **PASS** |
| Six enumeration and QDA asymptotic limit | **PASS** |
| Exact centered gain `abs(K)·TV/64` | **PASS** |
| Arbitrary asymmetric normalized-curvature theorem | **INVALID_BUG_FOUND** |
| Signed versus unsigned derivative theorem | **INVALID_BUG_FOUND** |
| Classical binary-value normalization | **INVALID_BUG_FOUND** |
| R54 frozen policy reconstruction | **PASS** |
| R55 primary and secondary adjudications | **PASS** |
| R55 recognition and negative-tail statistics | **PASS** |
| Common-weight comparator interpretation | **PASS_WITH_AMENDMENTS** |
| R44 engineering numerical evidence | **PASS** |
| Engineering applicability claims | **PASS_WITH_AMENDMENTS** |
| R52 archived VAR boundary | **PASS** |
| Literature identifiers, dates and licenses | **PASS** |
| Literature substantive comparison | **PASS_WITH_AMENDMENTS** |
| Figure numerical reproduction | **PASS** |
| Figure presentation | **PASS_WITH_AMENDMENTS** |
| Markdown tables, relative links and source-path hygiene | **PASS** |
| GPU accounting | **PASS** |
| Documentary holdout custody | **PASS** |
| **Overall R56-PAPER-v2 verdict** | **`INVALID_BUG_FOUND`** |
| **Final Plan-A push readiness** | **`BLOCKED`** |

### Required publication gate

1. Correct the curvature domain, unsigned derivative, and binary experiment-value normalization.
2. Narrow the interleaving magnitude and engineering necessity claims.
3. Correct the common-weight static-comparator interpretation and remaining literature qualifications.
4. Scope historical precision guarantees accurately.
5. Regenerate the figure with the presentation amendments and perform a targeted read-only closure audit.

**The R55 empirical discovery survives independent re-audit.** The outstanding blockers concern mathematical scope and scientific reporting. All can be addressed using the existing evidence, preserving the full remaining **42.4126 GPU-min** authorization and every recorded holdout lock.

**Audit completed read-only. No repository modifications, GPU execution, sealed-data access, or publication operations occurred.**