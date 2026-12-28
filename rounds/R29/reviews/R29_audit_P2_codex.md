# R29-P2 — Independent forensic audit

**Binding verdict — `INVALID_BUG_FOUND`**

The numerical results reproduce. The primary experiment changes the registered field definitions, and the implemented S1 check omits missing-annotation integrity. The analytical ordering theorem survives independently. The adaptive-feedback claim fails.

## 1. Artifact and resource audit — PASS

All five ledger SHA-256 digests and byte counts matched independently. No missing or extraneous artifacts. The 777-byte ledger correctly excludes itself.

| Artifact | Verified bytes | Ledger lines |
|---|---:|---|
| `PILOT_REPORT.md` | 2,533 | 5–8 |
| `compute_charge.jsonl` | 206 | 9–12 |
| `per_receipt_eval_losses.csv` | 787,004 | 13–16 |
| `pilot_summary.json` | 171,422 | 17–20 |
| `run_r29_p2.py` | 45,192 | 21–24 |

The single append-mode receipt records `733.6646 CPU-s = 12.227743333333333 core-min`, `0 GPU-min`. Within budget. Timing ends before self-replay and publication. Historical append-only integrity cannot be established from one snapshot.

Evidence — `sha256_ledger.json:1–26`, `compute_charge.jsonl:1`, `run_r29_p2.py:683–707,799–805`.

## 2. S1 — CONTRACT FAILURE

Both permitted split hashes match the manifest. Independently reconstructed results follow.

| Cohort | FIT receipts/clusters | EVAL receipts/clusters | FIT threshold | FIT counts, states 0–7 |
|---|---:|---:|---:|---|
| Strict | 171/96 | 226/120 | 36,000 | 19,29,21,17,18,17,30,20 |
| Full | 271/158 | 426/178 | 38,000 | 13,74,29,23,20,41,44,27 |

Zero intersecting cluster IDs, receipt IDs or ground-truth hashes. Both thresholds and joint priors reproduce exactly from FIT. No EVAL-dependent optimization found.

Evidence — `r29_p2_cord_train_manifest.json:8–27`, `run_r29_p2.py:374–398,421–448,481–518`, `pilot_summary.json:278–323,3216–3261`.

**Blocking defects**

- **Endpoint substitution.** The contract requires tax/change *presence*. Primary uses *positive amounts*. This changes 27/171 FIT and 55/226 EVAL source states. Receipt 375 explicitly has change present but nonpositive and becomes state 6 instead of 7. `R29_adversarial_review.md:118`, `run_r29_p2.py:380–398`, `cord_train_fit.json:613–625,1250–1262`, `cord_train_eval.json:522–534`, `per_receipt_eval_losses.csv:12,1172`.
- **Incomplete S1 implementation.** Full EVAL includes 145 missing subtotal blocks, 61 missing payment blocks, six missing both, totaling 200 affected receipts. Missing fields become zero. S1 tests only cluster count and disjointness. `R29_adversarial_review.md:126`, `run_r29_p2.py:392–398,424–438`, `cord_train_eval.json:782–794`, `per_receipt_eval_losses.csv:1192`.
- **Template independence overstated.** The custodian advertises Jaccard and prefix matching but implements exact hashes and distinctive-item matching only. The numerical cluster-count requirement passes. Genuine template independence remains unverified. `prepare_r29_p2_cord_train_custodian.py:170–179,206–227`.

The fetch path selects train parquet files and projects `ground_truth` only. The manifest reports 800 rows and 22 exclusions. Historical zero-image transfer and zero holdout access cannot be independently certified from permitted artifacts because the raw-cache branch lacks provenance verification. No prohibited data was accessed during this audit.

Evidence — `prepare_r29_p2_cord_train_custodian.py:230–235,255–295`, `r29_p2_cord_train_manifest.json:4–11`.

## 3. Exact enumeration — PASS WITH SYMMETRY QUALIFICATION

For observation \(k=(y,J)\), the receiver marginalizes both \(F\) outcomes using only \(e_{2,\bot}\) and \(e_{2,g(k)}\). Consequently,

\[
\min_{e_{2,0},e_{2,1}}L
=\min_{e_{2,0}}L_0+\min_{e_{2,1}}L_1.
\]

The decoupling is exact. Complementing all final encoders relabels the final observation. Complementing \(g\) exchanges response encoders. Complementing \(e_1\) requires exchanging the corresponding delivered-observation rows of \(g\). These transformations preserve arbitrary source priors.

**Edge case found.** For fixed asymmetric \(g=7\), strict FIT, uniform intent, \(r=.90\), restricting \(e_1<128\) yields `0.304093567251462`; allowing all first messages yields `0.303362573099415` at \(e_1=240\). Independent canonicalization across regimes therefore lacks a general proof for shared \(g\). My complete orientation search confirmed **all 20 reported shared-baseline optima remain correct**. The comments also incorrectly identify the canonical zero bit as bit 0 instead of bits 7 and 5.

Evidence — `run_r29_p2.py:41–44,128–143,182–219,222–251,308–323`.

Independent integer enumeration reproduced **14/14** analytical cells.

| Protocol | \(r=.50\) | \(r=.90\) |
|---|---:|---:|
| Unrestricted | .3750 | .3000 |
| Common-first | .4375 | .3000 |
| ACK/NACK | .3750 | .3750 |
| Constant feedback | .3750 | .3750 |
| No intent | .3750 | .3750 |
| Fixed \(J\) | .3750 | .3000 |
| Unrestricted 80/20 | .3000 | .3000 |

All 11 analytical sweep points reproduce \(L^*(r)=\min(3/8,3/4-r/2)\). The 80/20 control eliminates strict reversal.

Evidence — `R29_adversarial_review.md:82–110`, `pilot_summary.json:6–276`.

## 4. Independent numerical replay — PASS

CPU-only Python verification used `OMP_NUM_THREADS=1`, independent integer posterior accumulation with hidden \(F\), and 20,000 paired PCG64 draws, seed `20261229`, linear percentiles.

| Independently checked quantities | Count | `max_abs_diff` |
|---|---:|---:|
| Analytical cells | 14 | `5.551115123125783e-17` |
| Empirical optimized FIT losses | 140 | `5.551115123125783e-17` |
| Protocol state losses | 1,280 | `1.1102230246251565e-16` |
| CSV receipt losses | 52,160 | `1.1102230246251565e-16` |
| EVAL expected losses | 220 | `8.326672684688674e-17` |
| Empirical sweep losses | 132 | `5.551115123125783e-17` |
| Direct CSV means | 180 | `0.0` |
| Bootstrap points / CI endpoints | 180 / 360 | `0.0` |

**Overall `max_abs_diff = 1.1102230246251565e-16 ≤ 1e-12`.**

Evidence — `per_receipt_eval_losses.csv:1–3261`, `pilot_summary.json:325–3214,3263–6153`, `run_r29_p2.py:66–125,271–301,543–624`.

### Uniform-intent gate replay

| Cohort / contrast | Receipt-weighted point [95% CI] | Cluster-weighted point [95% CI] |
|---|---|---|
| Strict S2 low | .049779 [.039893,.061193] | .055584 [.042107,.069916] |
| Strict S2 high / S3 high / increase | .042035 [.024104,.064516] | .050874 [.031631,.070525] |
| Full S2 low | .054577 [.039308,.071800] | .047686 [.034633,.061529] |
| Full S2 high / S3 high / increase | .029695 [−.008990,.067204] | .060506 [.028117,.092749] |
| Strict S4 vs switch | .039436 [.022241,.053268] | .033077 [.014025,.051760] |
| Full S4 vs switch | .001262 [−.016676,.016593] | .011898 [−.005272,.029002] |
| Both S4 vs shared feedback / fixed \(J\) | **0 [0,0]** | **0 [0,0]** |

Implemented gates reproduce exactly — strict `T/T/T/F`, sensitivity `T/F/F/F`. Full sensitivity fails under binding receipt weighting despite passing cluster-weighted S2/S3.

Evidence — `pilot_summary.json:716–860,3106–3113,3654–3798,6044–6051`.

## 5. Corrected-definition diagnostic

I independently re-enumerated the same strict cohort using registered presence fields and the unchanged FIT threshold.

| Receipt-weighted contrast | Point | 95% CI |
|---|---:|---|
| S2 low | .032632743363 | [.018072289157,.047413793103] |
| S2 high | .032411504425 | [.019905649200,.048341264958] |
| S3 high / increase | .024668141593 | [.014118363869,.037817258883] |
| S4 vs shared \(g=24\) | **0** | **[0,0]** |

Both weighting schemes clear S2/S3. This independent diagnostic supports the narrowed conclusion while exposing the incorrect published endpoints.

Inputs — `cord_train_fit.json:1–3525`, `cord_train_eval.json:1–5540`, `R29_adversarial_review.md:118–131`.

## 6. Binding disposition for `R29_summary_zh.md`

**`INVALID_BUG_FOUND`**

保留公平独立比特模型下的精确排序反转定理及 80/20 负对照。严格子集按预注册字段存在性重新枚举后，S2、S3 仍通过，但原始主实验存在字段定义替换及 S1 检查不完整，不能直接认定为合规实证验收。永久终止自适应反馈语义反转主张。共享反馈基线达到相同最优损失，增益严格为零。不得宣称全样本稳健性或真实模板独立性已获验证。