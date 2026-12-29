=== [agy-codex Summary] ===
exit_code  : 0
session_id : 01a2c337-1690-7081-96d8-5a0fdfc0f594
workdir    : <WORKTREE>
sandbox    : read-only
result_md  : <ISOLATED_HOME>/tmp/agy-codex-runs/20261230-031136-3186883/result.md
full_log   : <ISOLATED_HOME>/tmp/agy-codex-runs/20261230-031136-3186883/exec.log
=== [Codex Result] ===
# R52-C1 — Independent forensic audit

## Binding verdict — `PASS_WITH_AMENDMENTS`

**The numerical results and inspected holdout isolation pass. The report requires substantive scientific and precision-related amendments.**

I independently reproduced all 50 sweep rows and all 90 stored paired confidence intervals with **`max_abs_err = 0.0`**. However, the claimed bit-for-bit invariance is demonstrably false, and the prototype-attraction diagnostics establish strong descriptive evidence without identifying a unique causal mechanism.

No repository files were modified. All six R52-C1 artifact hashes remained unchanged throughout the audit. GPU usage was zero.

## 1. Verification scorecard

| Audit component | Result |
|---|---|
| ALOI-CONFIRM isolation | **PASS** |
| ALOI-CALIB image SHA-256 verification | **7,200/7,200** |
| COIL-100 archive and extracted images | **7,200/7,200** |
| Receiver-fold construction | **40/40 PASS** |
| Mask, source and index alignment | **560/560 PASS** |
| R51 parity at cap 100 | **20/20 arrays, byte-identical** |
| Sweep CSV recomputation | **50/50 rows, `0.0` error** |
| Sweep JSON recomputation | **`0.0` error** |
| Exact midpoint policy hashes | **600/600 identical** |
| Paired confidence intervals | **90/90, `0.0` error** |
| Saturation at caps 300, 1000, 5000 | **0/360** |
| Bitwise invariance across high caps | **FAIL** |
| Prototype forensic CSV/JSON consistency | **PASS** |
| Independent real-score forensic replay | **NOT_RUN — raw scores absent** |
| Causal interpretation | **AMEND** |

## 2. Holdout isolation and R51 parity

The [R52 runner](experiments/R52-C1_unbounded_beta_score_forensics/run_r52_c1.py#L325-L400) delegates data loading to the [R51 loader](experiments/R51-C1_threeway_crossdomain_fusion/run_r51_c1.py#L134-L191).

The inspected execution path contains **zero ALOI-CONFIRM data or manifest reads**. I did not access either during this audit. Historical process-level I/O cannot be independently certified without execution traces.

I verified the committed calibration manifest, every image hash, byte count, object-to-class mapping, view index and angle. The authenticated COIL archive also matched every extracted image, with zero exact image-hash overlap against ALOI-CALIB.

### Four-fold isolation

All indices are zero-based manifest positions.

| Fold | Train | Calibration | Evaluation |
|---|---|---|---|
| 0 | 50–99 | 25–49 | 0–24 |
| 1 | 75–99, 0–24 | 50–74 | 25–49 |
| 2 | 0–49 | 75–99 | 50–74 |
| 3 | 25–74 | 0–24 | 75–99 |

Every object appears twice in the designated training partition, once in calibration and once in evaluation.

CPU fixtures tracing the actual receiver construction verified all 40 receiver-fold combinations and 560 mask-level source/index assignments.

The disjointness guarantee applies to queries and head training. All receivers use a shared 100-class closed-set gallery.

### Exact R51 parity

Direct comparison of the two NPZ archives at `beta_cap=100` established:

| Quantity | Verified | `max_abs_err` |
|---|---:|---:|
| Evaluation utilities | 8,000/8,000 | 0.0 |
| Calibration utilities | 320/320 | 0.0 |
| Fitted temperatures | 120/120 | 0.0 |
| Temperature statuses | 120/120 | Exact |
| Receiver `u3` | 10/10 | 0.0 |

The parity claim is fully supported, including substantially more than the runner's printed `u3` comparison.

## 3. Independent numerical recomputation

I used the specified frozen Python 3.10.12 interpreter with `-I -B`, the requested `py_overlay_r19`, NumPy 2.2.6 and the original [exact_policy_core_v2.py](experiments/R50-C1_cross_arch_strong_fusion/exact_policy_core_v2.py).

The independent implementation consumed the saved utility arrays, reconstructed the exact rational switching roots, solved the horizon-16 policies using the reference core, and independently evaluated the per-object policy rewards.

Bootstrap settings were `BOOT_SEED=20261232`, 20,000 paired object draws and the first 2,000 draws for geometric contrasts.

| Recomputed artifact | Numerical cells | `max_abs_err` |
|---|---:|---:|
| Sweep CSV | 1,200 | **0.0** |
| Sweep JSON, excluding supplied beta inputs | 2,782 | **0.0** |
| Paired JSON | 270 | **0.0** |
| **Total** | **4,252** | **0.0** |

All 200 calibration midpoint policies were valid. All 600 decision hashes matched exactly. All 200 within-receiver confidence intervals and 90 paired confidence intervals reproduced exactly.

**Reproducibility qualification.** R52 persists utilities but omits raw scores and per-object accuracy arrays. I independently reconstructed accuracy from the lossless R51 per-object accuracy arrays. The 600 R52 fitted temperatures were JSON inputs whose bounds, statuses, saturation counts and cross-cap consistency I verified. Independent temperature refitting requires the missing score tensors.

### Saturation and precision

| Receiver | Cap 50 | Cap 100 | Cap 300 | Cap 1000 | Cap 5000 | Maximum interior β at 5000 |
|---|---:|---:|---:|---:|---:|---:|
| DINO Frozen_FA | 0 | 0 | 0 | 0 | 0 | 23.931 |
| DINO QualityGate_3Way | 0 | 0 | 0 | 0 | 0 | 27.970 |
| DINO QualityGate_COIL | 0 | 0 | 0 | 0 | 0 | 26.811 |
| DINO LearnedAttn_3Way | 0 | 0 | 0 | 0 | 0 | 9.794 |
| DINO LearnedAttn_COIL | 0 | 0 | 0 | 0 | 0 | 30.987 |
| VGGT Frozen_FA | 12 | 9 | 0 | 0 | 0 | 189.530 |
| VGGT QualityGate_3Way | 12 | 11 | 0 | 0 | 0 | 244.430 |
| VGGT QualityGate_COIL | 12 | 11 | 0 | 0 | 0 | 226.190 |
| VGGT LearnedAttn_3Way | 11 | 0 | 0 | 0 | 0 | 73.003 |
| VGGT LearnedAttn_COIL | 12 | 10 | 0 | 0 | 0 | 118.558 |
| **Total /120** | **59** | **41** | **0** | **0** | **0** | |

### P1-01 — Bit-for-bit invariance fails

[REPORT.md line 35](experiments/R52-C1_unbounded_beta_score_forensics/REPORT.md#L35) explicitly claims bit-for-bit identity across the three high caps.

Direct binary64 comparison contradicts that claim.

| Quantity across 300, 1000, 5000 | Entries differing in ≥1 bit | Maximum pairwise absolute difference |
|---|---:|---:|
| Fitted β | 112/120 | `4.334310688136611e-11` |
| Evaluation utilities | 6,361/8,000 | `1.0889067425523535e-12` |
| Calibration utilities | 187/320 | `2.220446049250313e-15` |
| `u3` | 10/10 | `2.4202861936828413e-14` |
| `K_eval` | 10/10 | `1.2145839889399213e-13` |
| Evaluation width | 10/10 | `5.2388648974499574e-14` |
| Full − Static | 10/10 | `5.262283664375644e-15` |

For example, VGGT `QualityGate_COILtoALOI`, fold 2, three-view β gives:

```text
cap  300    184.08642249220574
cap 1000    184.08642249216730
cap 5000    184.08642249216240
```

These differences are consistent with the changing Brent root-finder bracket and its configured tolerances.

All high-cap policy hashes, selected actions, fold membership decisions and confidence-interval sign conclusions remain invariant.

The DINO claim of complete identity across all five caps also fails. Its maximum evaluation utility variation is `1.1102230246251565e-12`.

**Required replacement wording**

> All 120 fits are interior at each tested cap of 300, 1000 and 5000. The resulting utilities are numerically stable to approximately 1.1 × 10⁻¹² nat, with identical frozen policy decisions and unchanged inferential conclusions. Small binary64 differences remain across solver brackets.

## 4. All paired contrasts at cap 5000

LA denotes LearnedAttn, QG denotes QualityGate, FA denotes Frozen_FA, and COIL denotes COILtoALOI. Values are independently recomputed point estimates and paired 95% confidence intervals.

| Contrast | VGGT-L | DINOv2-B |
|---|---|---|
| LA_COIL − FA, `u3` | **+1.033772 [+0.741541, +1.329321]** | +0.323697 [−0.017728, +0.669882] |
| LA_3Way − FA, `u3` | **+1.548709 [+1.296634, +1.805729]** | +0.255544 [−0.043837, +0.565118] |
| LA_COIL − FA, F−St | **+0.009176 [+0.002962, +0.015307]** | +0.002929 [−0.002447, +0.008420] |
| LA_3Way − FA, F−St | **+0.012370 [+0.005443, +0.019274]** | +0.002249 [−0.002881, +0.007840] |
| LA_COIL − QG_COIL, F−St | **+0.010110 [+0.004356, +0.016239]** | +0.005473 [−0.006605, +0.017825] |
| LA_COIL − QG_COIL, F−6 | **+0.002778 [+0.002001, +0.003572]** | **+0.001427 [+0.000410, +0.002440]** |
| LA_COIL − QG_COIL, width | **+0.036918 [+0.016109, +0.084608]** | **+0.031624 [+0.019949, +0.049053]** |
| LA_COIL − QG_COIL, midpoint | **−0.146107 [−0.480899, −0.076531]** | **−0.131806 [−0.195247, −0.089725]** |
| QG_COIL − FA, `u3` | **+0.092534 [+0.062377, +0.124120]** | **+0.323273 [+0.250435, +0.402026]** |

**VGGT passes all 8/8 reported contrasts**, plus the additional stored QG_COIL versus FA utility contrast.

DINO passes 3/8 corresponding reported contrasts and 4/9 including the additional QG contrast. Its two LearnedAttn utility advantages and three Full−Static comparisons remain inconclusive.

These sign conclusions hold across all five tested caps.

### Missing preregistered ΔK

The [R52 research design](rounds/R52/R52_RESEARCH_DESIGN.md#L12) explicitly names ΔK. The runner stores receiver-level K but omits paired ΔK from `paired_by_cap`.

I independently supplied this missing contrast using 20,000 paired object draws.

| LA_COIL − QG_COIL | ΔK at cap 5000 | 95% CI |
|---|---:|---|
| DINOv2-B | +0.359658 | [+0.130403, +0.587685] |
| VGGT-L | +0.702822 | [+0.514496, +0.894313] |

Both remain positive across all five caps.

### P1-02 — Geometry validity and sharpening

Nine of the 200 evaluation-fold switching intervals are undefined under the exact core's positive-slope validity rule.

At each cap of 300, 1000 and 5000, VGGT fold 1 has negative singleton utility for:

- Frozen_FA, `u1 = −0.00651993`.
- QualityGate_3Way, `u1 = −0.00652049`.
- QualityGate_COILtoALOI, `u1 = −0.00652049`.

Consequently, Frozen_FA's `3/4` means three in-band and one undefined. Both QualityGate `1/4` results mean one in-band, two outside and one undefined.

All calibration midpoints remain valid, preserving the policy comparisons.

The geometric bootstrap also silently excludes **6/2,000** VGGT draws at each high cap. The published intervals correctly reproduce from the remaining **1,994** jointly valid draws. DINO retains all 2,000 draws.

I additionally tested the report's claim that removing the cap sharpens the distinction, using paired differences of contrasts between caps 5000 and 100.

| VGGT LA_COIL − QG_COIL | Change | Paired 95% CI |
|---|---:|---|
| Δwidth | +0.016665 | [+0.001875, +0.039794] |
| Δmidpoint | −0.078152 | [−0.302712, −0.046018] |
| ΔK | +0.018238 | [−0.018946, +0.056549] |
| Δ(F−St) | +0.001270 | [−0.001249, +0.003914] |
| Δ(F−6) | +0.000089 | [−0.000087, +0.000271] |

The evidence supports greater separation in width and midpoint. Increased policy amplification and increased ΔK remain inconclusive.

## 5. Hostile prototype-attraction audit

### P1-03 — Indexing passes, tie semantics differ

I inspected [compute_prototype_forensics](experiments/R52-C1_unbounded_beta_score_forensics/run_r52_c1.py#L69-L170) and executed it independently on synthetic fixtures with shuffled object indices.

All 2,400 synthetic queries passed independent checks of prediction, rank, score margins, restricted accuracy, centered accuracy and global object indexing.

**No index misalignment was found.**

There is a genuine tie-handling inconsistency.

| Operation | Tie convention |
|---|---|
| `eval_logprob_utility_nat` | Fractional credit among tied maxima |
| Forensic top-1 | First maximal class index |
| Restricted and centered accuracy | First maximal class index |
| True rank | Best possible tied rank |

The comment describing `1 + count(scores > true_score)` as tie-conservative is incorrect. It is optimistic minimum rank.

An adversarial wrong-class tie fixture produced `WrongInTrain50 = 25%` under the implementation versus `50%` with uniform tie credit.

For the real artifacts, forensic and sweep aggregate accuracies agree to `5.551115123125783e-17`. All 4,000 corresponding R51 object-mask hit counts are integral after scaling by 48.

This is reassuring. It cannot exclude ties among wrong classes or establish exact tie neutrality for the restricted and centered counterfactuals.

### P1-04 — Correct the conditional null

Every evaluation ground-truth class lies outside `train_idx`. Conditional on being wrong, an exchangeable prediction has 99 eligible wrong classes, comprising 50 training and 49 non-training classes.

The appropriate uniform conditional reference is therefore

\[
P(\hat y\in T\mid\hat y\ne y)=\frac{50}{99}=50.50505\%.
\]

The report's `50.0%` reference is incorrect.

Moreover, unequal prototype geometry makes even this corrected reference a descriptive benchmark. It does not supply a calibrated statistical null for these receivers.

### P1-05 — Strong empirical concentration, qualified mechanism

The saved forensic rates imply the following exact query counts.

| Three-view receiver | Correct /4,800 | Wrong predictions in designated training classes | Restricted correct /4,800 |
|---|---:|---:|---:|
| DINO LA_3Way | 169 | **4,605/4,631 = 99.4386%** | 2,099 |
| VGGT LA_3Way | 583 | **3,734/4,217 = 88.5464%** | 2,160 |
| DINO LA_COIL | 1,138 | 2,106/3,662 = 57.5096% | 1,618 |
| VGGT LA_COIL | 876 | 1,751/3,924 = 44.6228% | 1,197 |

The concentration is substantial. It is also robust against an explanation involving only a handful of evaluation objects.

Using the R51 per-object error counts, the reported concentration requires training-class errors on at least **98 DINO objects and 79 VGGT objects**.

The positive maximum-score margins of `+0.126544` and `+0.011473`, alongside negative average-score margins, further support selective competition from training prototypes.

However, the following limitations remain.

- The maximum-score margin and winning-class concentration are mechanically related.
- The unseen maximum includes the correct class, introducing asymmetry between the two candidate sets.
- Negative aggregate mean differences cannot exclude class-specific offsets, unequal score variance or prototype hubness.
- The experiment cannot uniquely distinguish memorization, residual feature rotation, score dispersion and other forms of training-class preference.
- For frozen and COIL-trained receivers, `train_idx` is a reference partition. Those models have no corresponding ALOI head-training classes.

The report should describe **strong evidence of training-class preference consistent with prototype attraction**. Its “Direct Forensic Proof” and “Smoking-Gun Confirmation” wording exceeds the evidence.

The claim that COIL training eliminates attraction completely must also be withdrawn. The DINO reference-partition error rate remains 57.51%, and cross-domain training changes object count, update count and initialization seeds.

### P1-06 — Clarify Unseen50Acc

The implementation correctly retains `cal_idx ∪ eval_idx`, masks the 50 designated training classes, and evaluates the same 25 evaluation identities per fold.

This is a valid restricted-gallery counterfactual. The candidate set contains 50 classes, while only 25 supply ground-truth evaluation queries in any fold.

The recorded `TrueRank` is computed across **all 100 classes**. It is not an unseen-only rank.

An additional useful interpretation follows from the reported counts.

| Receiver | Additional correct predictions after restriction | Fraction of training-class errors rescued |
|---|---:|---:|
| DINO LA_3Way | 1,930 | 41.91% |
| VGGT LA_3Way | 1,577 | 42.23% |

Removing training candidates therefore recovers substantial accuracy while leaving many errors unresolved.

The DINO `u3` and low accuracy are mathematically compatible. Its `u3 = 1.175888` implies geometric-mean true-class probability of **3.2410%**, exceeding the 1% uniform baseline. I independently confirmed 79 objects with zero three-view hits and positive utility.

### P1-07 — Calibration centering is confounded

The [centering estimator](experiments/R52-C1_unbounded_beta_score_forensics/run_r52_c1.py#L105-L107) uses calibration scores exclusively. I found no evaluation-query contamination.

Its interpretation nevertheless requires correction.

For a calibration candidate class, approximately `1/25` of the calibration queries are same-class queries. For every training or evaluation candidate class, that proportion is zero.

Thus the estimated column mean combines prototype bias with a class-dependent positive-match contribution. Subtraction can selectively penalize the 25 calibration candidates, none of which is a possible evaluation ground truth in that fold.

The frozen accuracy improvements are accurately reported:

- DINO Frozen_FA increases from 17.23% to 44.35%.
- VGGT Frozen_FA increases from 4.54% to 37.33%.

These results establish that calibration-based score centering improves accuracy under this particular split. They cannot independently diagnose pure prototype hubness.

A subsequent mechanism study should include positive-match-excluded column means, balanced calibration support, class-role permutation controls and object-level paired uncertainty estimates.

## 6. Required `AUDIT_AMENDMENT.md` dispositions

I recommend adopting the following eight binding amendments.

1. **Numerical stability.** Withdraw bit-for-bit invariance. Publish the actual maximum binary64 differences and unchanged policy decisions.
2. **Temperature scope.** Describe a finite-cap sensitivity sweep reaching interior solutions by cap 300. The original head-training logit-scale clamp remains unchanged. Scope the conclusions to the ten tested receivers.
3. **Prototype mechanism.** Replace causal proof language with strong descriptive evidence of training-class preference. Withdraw the complete-elimination claim for COIL transfer.
4. **Diagnostic semantics.** Correct the conditional reference to `50/99`, disclose deterministic tie-breaking, optimistic tied ranks, the 100-class rank definition and the restricted candidate set.
5. **Calibration centering.** Disclose unequal positive-class support and retain the centering improvement as a diagnostic counterfactual.
6. **Statistical completeness.** Add the DINO contrasts, paired ΔK estimates, undefined evaluation folds and effective geometric bootstrap sample sizes. Restrict sharpening claims to supported endpoints.
7. **Persistence and inference scope.** Disclose that raw score tensors, fitted heads, forensic per-object arrays and tie counts were not persisted. Confidence intervals condition on fitted heads, temperatures, frozen policies and the retrospective pooled BestFixedEval comparator. Repeated views and masks are dependent observations.
8. **Compute accounting.** Reconcile the inspected [QUEUE.json entry](QUEUE.json#L7361), which records a 10.0 GPU-minute cap and queued status, against the reported 18.5067 GPU-minutes and completed summary. The difference is 8.5067 GPU-minutes. I verified the wall-time conversion but did not independently authenticate GPU telemetry.

All displayed numerical entries in the report's two main tables and all 24 reported paired point/interval values agree with the underlying artifacts at their displayed precision.

---

**Final disposition — `PASS_WITH_AMENDMENTS`.**

R52-C1 establishes numerically robust high-cap utility and policy results, statistically supported VGGT geometric separation, and strong training-class error concentration. The precision claim, causal interpretation and diagnostic limitations require the amendments above.

**ALOI-CONFIRM remains sealed.** This audit provides zero authorization to access it.
