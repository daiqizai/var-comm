# Adversarial IEEE TCOM / JSAC review

**Recommendation: REJECT in its present form.** The registered ALOI primary results survive independent numerical recomputation. The strongest grounds for rejection concern attribution of those results to receiver mechanisms, unequal experimental capabilities, and overinterpretation of development-selected evidence.

I independently checked the archived JSONs, CSVs and per-object NPZ arrays using CPU-only, read-only calculations. No blind images were accessed, no inference was executed, and no repository files were modified.

## A. Top 3 reject-risk issues

### P0 — The claimed capability-matched mechanism has never been demonstrated

**Manuscript:** `paper/sections/03_method_protocol.tex:33`, `07_objectron_reinforcements.tex:4,16,23–25`, `paper/main.tex:35`.

The manuscript describes a controlled recognition-matched empirical contrast. Its actual evidence establishes a comparison between different frozen receiver implementations.

**First, ALOI fails the recognition-matching premise.**

| Blind LA − QG contrast | VGGT-L | DINOv2-B |
|---|---:|---:|
| Parameter-count ratio | 5.82× | 6.22× |
| ΔAcc3 (pp) | +12.19 [6.10, 18.58] | +10.44 [3.56, 17.54] |
| Δu3 (nat) | +0.688 [0.427, 0.953] | +0.225 [−0.153, 0.612] |

Source: `R57-A1_archival_reverify/r57_recognition_gap_table.csv:4,6,8`.

The DINO development accuracy gap of −0.625 pp becomes +10.4375 pp on confirmation. The blind utility interval spanning zero establishes neither utility equivalence nor isolated mechanism attribution.

**Second, Objectron R2A fails its own registered matching criterion.**

| R2A AllView − MVOnly | VGGT-L | DINOv2-B |
|---|---:|---:|
| Eligible checkpoints | 0/20 | 0/20 |
| ΔAcc3, 95% CI (pp) | −0.25 [−6.75, 6.00] | 0.00 [−5.50, 5.50] |
| Δu3, 95% CI (nat) | −0.0985 [−0.2221, 0.0225] | +0.0174 [−0.1299, 0.1685] |
| ΔAcc1, 95% CI (pp) | +10.08 [−0.67, 20.83] | +6.00 [−2.42, 14.50] |

Sources: `R58-M12_objectron_dev_lock/r58_objectron_dev_summary.json:2181–2211,4223–4253` and `rehearsal_dev_calib/summary.json:7426–7481`.

Neither Acc3 interval fits inside the registered `[-4,+4] pp` equivalence bounds. VGGT-L additionally fails the separate `|Δu3| ≤ 0.05 nat` point criterion. Both singleton accuracy intervals include zero.

Moreover, MVOnly uses a fixed 18-epoch training run, while AllView receives a 20-checkpoint selection opportunity, different singleton loss weighting, training masks and seeds. The selected VGGT checkpoint uses 16 epochs.

Source: `run_r58_objectron_dev_explore_and_freeze.py:623–679`.

**The decisive additional finding:** I independently bootstrapped the VGGT-L MVOnly curvature using the archived 100 object-level utility vectors, 20,000 resamples and rehearsal seed `20261259`.

\[
\widehat K=-0.277995,\qquad
95\%\ \mathrm{CI}=[-1.2831,\,+0.6895]\ \mathrm{nat}.
\]

Only 70.51% of bootstrap replicates have negative \(K\). The observed reversed roots are numerically correct, but the evidence for population-level negative curvature is weak.

**Reviewer verdict:** Retain `UNMATCHED_SENSITIVITY_ARM` throughout, including headings and abstract. The experiment cannot support a causal singleton-capacity explanation.

---

### P1 — Receiver-specific utility scaling compromises the fairness of the central comparison

**Manuscript:** `paper/sections/02_system_model.tex:10,17`, `06_aloi_confirm.tex:27–28,53–56,68–87`.

The primary comparison evaluates each receiver at its own development midpoint. This is a legitimate registered diagnostic, but it changes the operating weight between receivers.

More seriously, even a common numerical \(w\) leaves the auxiliary reward receiver-dependent:

\[
U_o(\mathrm{AAB},m;w)
=u_o(m\wedge6)+wX_3u_o(1).
\]

At \(w=0.34\), the mean auxiliary reward conditional on successful delivery is therefore:

| Backbone | LA (nat) | QG (nat) | Ratio |
|---|---:|---:|---:|
| VGGT-L | 0.29079 | 0.06807 | 4.272× |
| DINOv2-B | 0.27379 | 0.14961 | 1.830× |

Source: `R55-CONFIRM_aloi_bifurc_blind/summary.json:435–443,478–486,650–658,693–701`.

Calling Table IV a fair common operating-weight comparison requires qualification. Its receivers face different absolute auxiliary rewards.

The observed reversals further constrain the interpretation.

| Cohort and comparison | \(w\) | Δ(Full−Six), mnat [95% CI] |
|---|---:|---:|
| ALOI VGGT LA−QG | 0.34 | −0.2402 [−1.1304, +0.6144] |
| ALOI DINO LA−QG | 0.34 | −1.3928 [−2.4376, −0.4346] |
| Objectron DEV VGGT R2A | 0.30 | −0.7415 [−6.0578, +4.7652] |
| Objectron DEV DINO R2A | 0.30 | −0.4917 [−6.8005, +5.8602] |
| Objectron DEV DINO R1 | 0.25 | −1.0918 [−5.4270, +3.1344] |

Sources: `r57_common_weight_la_minus_qg.csv:9,18` and `rehearsal_dev_calib/summary.json:617–626,4209–4218,4255–4264`.

All three Objectron reversals are point-estimate reversals. The DINO ALOI reversal has pointwise \(p=0.00704\), but an exploratory Holm correction across the 18 backbone-by-weight comparisons gives \(p=0.09152\).

There is also substantial redundancy between the primary endpoint and M1. Independently recomputed object-level correlations between Δ(Full−Six) and ΔK are **0.99781 and 0.99533**. Counting these as independent corroborating mechanisms would materially exaggerate the evidence.

---

### P2 — Development selection, inconsistent uncertainty reporting and custody overstatement

**Manuscript:** `paper/sections/03_method_protocol.tex:30–33`, `07_objectron_reinforcements.tex:19–25,71,77–84`, `09_appendix.tex:143–171`.

The Objectron evaluation views contribute to checkpoint selection, midpoint construction, policy freezing and reported development outcomes. The resulting bootstrap intervals condition on the selected configurations. They omit checkpoint-selection and policy-estimation uncertainty.

Sources: `run_r58_objectron_dev_explore_and_freeze.py:630–679,743–795`, `eval_objectron_blind.py:818–840,987–1015`.

The manuscript also mixes two bootstrap runs without disclosure. Section VII uses exploratory seed `20261258`, whereas Fig. 3 and the locked rehearsal use `20261259`.

The custody record supports zero blind model inference. However, the claim of independently verified zero historical GPU compute exceeds the independent audit's evidence. Historical kernel telemetry was unavailable.

Source: `rounds/R58/reviews/R58_audit_go_v6_codex.json:11–23`.

The audit additionally recorded incomplete exception-path billing at audit time. The current evaluator has subsequently changed to `except BaseException` at `eval_objectron_blind.py:1640`. These versions should be distinguished explicitly.

## B. Verified exact checks

### B1. Table-by-table numerical audit

| Table | Verdict | Findings |
|---|---|---|
| III | **Two corrections** | E2 lower CI rounding and DINO M2 permutation denominator |
| IV | PASS numerically | Displayed points, CIs, retention and charged utilities reproduce. BestEv* uncertainty needs qualification |
| V | PASS numerically | All 20 arm-level metric records reproduce, including merged FA/QG rows |
| VII | PASS | All 20 Natural receiver rows reproduce |
| VIII | PASS numerically | All 48 grid points and displayed intervals reproduce. Zero-shot CIs are omitted |
| IX | PASS at displayed precision | All eight pairwise residual rows reproduce. The stated upper bound is too small |
| X | **Corrections required** | Hash prefixes match, decoded-view denominator is wrong, ledger rounding requires explanation |

### B2. ALOI confirmation survives independent replay

| Endpoint | Mean (mnat) | 95% CI | Bonferroni 97.5% CI | Holm-2 |
|---|---:|---|---|---:|
| E1 | 2.347854 | [1.618593, 3.097595] | [1.515937, 3.205566] | 0.0000199998 |
| E2 | 2.006866 | [0.882483, 3.166844] | [0.726149, 3.326118] | 0.0003699963 |

Source: `R55-CONFIRM_aloi_bifurc_blind/summary.json:41–117`.

I reproduced both primary endpoints and all eight secondary tests, including the sampled sign-flip and receiver-swap calculations.

- **Table III, `06_aloi_confirm.tex:28`** — E2 lower 95% CI must be **+0.882**, currently +0.883. Avoid double rounding.
- **Table III, line 35** — DINO M2 has **20,000/20,000 valid permutations** and **19,999/20,000 valid bootstraps**. The table attaches the latter count to swaps. See `summary.json:242–266`.
- **Section VI, line 102** — The conjunction of LA \(u_3\ge0\) **and** positive LA Full−Six occurs in **5/25 VGGT** and **16/39 DINO** negative contrasts. The quoted 7/25 and 22/39 count positive LA Full−Six alone. This is a genuine logical-denominator error, independently verified from `per_object_utilities.npz`.
- **Section VI, line 100** — The exact count-derived DINO DEV Acc3 upper endpoint is 6.375 pp. The CSV stores `6.374999999999999`. Use 6.375 or consistently rounded 6.38.
- **Section VI, line 103** — The BSC and causal-HMM stress values reproduce. Explicitly identify the Markov estimates as causal-HMM results.

The cross-backbone counts correctly sum to 100: 50 both positive, 36 opposite signs and 14 both negative. Pearson \(r=0.453519\), Spearman \(\rho=0.394971\). No pooling into 200 observations was found.

I found no substantive mnat-versus-pp conversion error.

### B3. Section VII confidence-interval discrepancies

Replace the eight prose intervals at `07_objectron_reinforcements.tex:22–24` with the locked rehearsal values below.

| Contrast | Manuscript CI | Locked rehearsal CI |
|---|---|---|
| VGGT zero-shot L2 | [−4.988, −1.861] | **[−5.002, −1.858]** |
| DINO zero-shot L2 | [−2.899, −0.548] | **[−2.889, −0.542]** |
| VGGT zero-shot Natural | [−15.024, −13.368] | **[−15.024, −13.364]** |
| DINO zero-shot Natural | [−1.404, −0.407] | **[−1.406, −0.414]** |
| VGGT R1 | [1.550, 5.146] | **[1.541, 5.191]** |
| DINO R1 | [0.469, 3.469] | **[0.445, 3.448]** |
| VGGT R2A | [4.777, 11.236] | **[4.836, 11.266]** |
| DINO R2A | [1.676, 9.297] | **[1.674, 9.260]** |

Source: `rehearsal_dev_calib/summary.json:7282–7425`. All units are mnat. None of these eight corrections changes the sign conclusion.

An omitted adverse diagnostic deserves publication. R2A has **54/100 opposite-sign object contrasts across backbones**, with Pearson \(r=-0.28447\). Only 37 objects benefit on both backbones.

Source: `rehearsal_dev_calib/summary.json:7627–7632`.

### B4. Exact-Iso-1V and freezing integrity

I verified all **4,800 singleton utility and accuracy comparisons** across eight arm pairs, 100 objects and three singleton masks. Every comparison was bit-identical. All 80 frozen DEV reference arrays also matched the rehearsal arrays byte-for-byte.

Two qualifications remain.

- Singleton parity is enforced by explicitly sharing FA singleton scores, as documented in `run_r58_objectron_dev_explore_and_freeze.py:704–716`. This validates the intervention construction. The algebraic residual check is a consistency test using the same underlying utilities.
- The largest signed-width residual is **2.3418766925686896 × 10⁻¹⁷**, exceeding the claimed `≤2.34×10⁻¹⁷`. Use `≤2.35×10⁻¹⁷` in `main.tex:35`, `07_objectron_reinforcements.tex:25` and `09_appendix.tex:44`. Source: `rehearsal_dev_calib/summary.json:7493–7498`.

The R58 manifest contains 32 head files, five backbone artifacts and 360 policy entries. Its 120 temperature slots comprise **108 marked `interior` and 12 marked `shared_fixed_f1`**. Each policy entry contains three history-decision bitmaps. Use consistent counting terminology across Sections III and VII.

### B5. Blind separation and GPU custody

**I found no explicit sentence reporting Objectron DEV results as completed blind confirmation.** The abstract, Section VII results, figure caption and Appendix correctly identify the blind cohort as `NOT_RUN`.

However, `03_method_protocol.tex:33` prematurely describes achieved recognition matching and testing on unseen evaluation objects. This is inconsistent with the realized study status.

| Custody item | Verified result |
|---|---|
| ALOI R55 | 1/1 consumed, 100 objects |
| Objectron attempt 1 | 0 videos, 0 JPEGs, 0 inference |
| Objectron attempt 2 | 100 Stage-1 objects, 10 decoded directories, 90 JPEGs, 0 inference |
| Objectron attempt 3 | Lock absent according to blocker receipt |
| R54–R58 billed subtotal | 27.7921 GPU-min |
| R59 active compute | 0.0000 GPU-min recorded |
| Conservative ledger | 62.6255/60.0000 GPU-min, NO-GO |

Sources: `R59-BLIND_objectron_joint_eval/ATTEMPT_1_ABORT_RECEIPT.json:10–17`, `ATTEMPT_2_TRANSPORT_ABORT_RECEIPT.json:10–35`, `NOT_RUN_BLOCKER_RECEIPT.json:8–29`.

**Table X corrections:**

1. `09_appendix.tex:157` labels 7,200 decoded views. R55 actually verified 7,200 target members, decoded **4,800 PNGs**, and skipped 2,400 calibration views. See `R55/summary.json:22–28`.
2. The exact idle duration is \(2090/60=34.833333\ldots\) min. The ledger's 34.8334 is the sum of individually rounded charges. Direct conversion yields 34.8333 and a total of 62.6254. Preserve the billed ledger and disclose the rounding convention.
3. The 27.7921 subtotal includes conservatively billed failed and full-process runs. Calling it exclusively active compute is imprecise. See `r58_gpu_ledger_receipt.json:10–75`.
4. All eight displayed digest prefixes/suffixes agree with their source records. I independently hashed the public manifest, preregistration and both abort receipts. Private bundle and JPEG contents remain custody attestations in this review.

## C. Concrete minimal evidence-based fixes for R60

| Priority | Required revision |
|---|---|
| **P0** | Replace “controlled recognition-matched” and “Iso-3V” result labels with **parameter-matched, recognition-unmatched sensitivity comparison**. Publish both Acc3 and u3 intervals alongside R2A gains. |
| **P0** | Report the negative-K bootstrap interval and 54/100 R2A cross-backbone sign disagreement. Remove causal claims about residual collapse, singleton allocation and overfitting unsupported by independent interventions. |
| **P1** | Define E1/E2 explicitly as receiver-specific DEV-midpoint contrasts. Explain the receiver-dependent auxiliary reward. Add a fixed absolute auxiliary-reward sensitivity analysis using archived utilities, clearly labeled exploratory. |
| **P1** | Standardize Section VII and Fig. 3 on the rehearsal bootstrap. Label all DEV intervals as conditional on development selection. Publish the omitted zero-shot grid CIs. |
| **P1** | Qualify `BestFixedEval*` intervals as selection-unadjusted. The evaluator chooses the winning static action before bootstrapping (`eval_confirm_blind.py:496–508`). |
| **P2** | Correct the Table III denominator, rounding, negative-tail conjunction, residual bound, temperature accounting, decoded-view count and GPU ledger descriptions. |
| **P2** | Distinguish committed numerical replay from full private-artifact reproduction. `09_appendix.tex:143` overstates repository-only reproducibility, given the private inputs required by `paper/README_REPRODUCE.md:23–30`. |

**Suggested replacement for the central empirical claim**

> A preregistered blind evaluation on 100 shared ALOI objects confirms larger receiver-specific midpoint adaptation gains for LearnedAttn_COIL than QualityGate_COIL on both backbones. Recognition capability and parameter count differ between receivers. Objectron development experiments provide additional sensitivity evidence under parameter matching and exact singleton sharing. Three-view recognition equivalence remains unestablished, and Objectron blind evaluation remains unexecuted.

**Bottom line:** The ALOI confirmation is numerically defensible. The manuscript's greatest vulnerability is the gap between confirming a paired receiver contrast and establishing why that contrast occurs. R60 can substantially improve its defensibility through existing evidence and narrower claims without consuming another holdout or GPU minute.