=== [agy-codex Summary] ===
exit_code  : 0
session_id : 01a2c30b-74ad-7e70-acf9-ea8b508dc5e9
workdir    : <WORKTREE>
sandbox    : read-only
result_md  : <ISOLATED_TMP>/agy-codex-runs/20261230-022357-633030/result.md
full_log   : <ISOLATED_TMP>/agy-codex-runs/20261230-022357-633030/exec.log
=== [Codex Result] ===
# R51-C1 — Independent forensic audit

## Binding verdict — `PASS_WITH_AMENDMENTS`

**The numerical artifacts and holdout isolation pass. The unqualified scientific conclusions do not.**

All 160 CSV rows reproduce exactly, and all 640 exact-policy comparisons pass bit-for-bit. I found no numerical corruption or unauthorized holdout access in the inspected execution path. However, the report incorrectly declares all preregistered endpoints successful and overstates several causal conclusions.

| Audit component | Result |
|---|---|
| ALOI-CALIB manifest and image integrity | **PASS — 7,200/7,200** |
| ALOI-CONFIRM isolation | **PASS** |
| COIL-100 archive and extracted images | **PASS — 7,200/7,200** |
| Object-disjoint folds | **PASS — 64/64** |
| Exact policy implementations | **PASS — 640/640** |
| Independent H=16 likelihood enumeration | **PASS** |
| NPZ, JSON and CSV numerical recomputation | **PASS — `max_abs_err = 0.0`** |
| Preregistered Q1 | **FAIL — midpoint criterion missed** |
| Preregistered Q2 | **PASS in substance — exact equality caveat** |
| Preregistered Q3 | **PARTIAL — 3/4 cross-domain receivers pass** |
| Unbounded temperature sensitivity | **NOT_RUN — raw scores unavailable** |

Read-only audit completed using the requested frozen Python interpreter, `-I -B`, and `py_overlay_r19`. GPU expenditure was **0.0 GPU-min**. No repository files were modified.

---

## 1. Holdout isolation and preprocessing

### ALOI-CALIB

The [runner, lines 134–164](experiments/R51-C1_threeway_crossdomain_fusion/run_r51_c1.py#L134-L164), reads only the R28 calibration manifest and verifies each image's size and SHA-256.

I independently verified:

- All 100 object IDs against the deterministic R28 ranking.
- All 7,200 canonical `ALOI_CALIB/<object>/<image>.png` paths.
- Every image's SHA-256, byte count, RGB mode, dimensions and angle.
- 7,200 unique image hashes and no image or object-directory symlinks.
- The manifest matches its committed Git version byte-for-byte.

The inspected runner contains **zero ALOI-CONFIRM data or manifest reads**. I did not access either. Historical process-level I/O cannot be independently attested without execution traces.

### Fold isolation

All indices below are zero-based manifest positions.

| Fold | Train | Unseen calibration | Evaluation |
|---|---|---|---|
| 0 | 50–99 | 25–49 | 0–24 |
| 1 | 75–99, 0–24 | 50–74 | 25–49 |
| 2 | 0–49 | 75–99 | 50–74 |
| 3 | 25–74 | 0–24 | 75–99 |

I checked the saved indices and independently traced the runner's training and scoring calls using in-memory CPU fixtures.

- **3Way:** All 16 receiver-fold combinations are strictly disjoint.
- **COILtoALOI:** All 16 combinations train exclusively on COIL, with disjoint ALOI calibration and evaluation queries.
- **2Way:** All eight combinations intentionally reuse the 50 training objects for calibration. Their evaluation objects remain disjoint.
- **Frozen:** All 24 combinations have disjoint calibration and evaluation queries.

Every receiver evaluates exactly 100 unique physical ALOI objects.

**Qualification:** The protocol uses a shared 100-class gallery, including evaluation identities as gallery candidates during calibration. This is valid closed-set recognition. The report should specify query and head-training disjointness.

### COIL-100 and optical seeds

All 7,200 extracted COIL images matched the ZIP authenticated by the R22 manifest. All were native RGB 128×128 images. There was zero exact file-hash overlap with ALOI-CALIB.

The 15° subgrid, 60° triplet spacing, L2 degradation and seed offsets are correctly implemented.

| Dataset | Calibration RNG seeds | Evaluation RNG seeds |
|---|---|---|
| ALOI | 240102, 240202 | 241102, 241202 |
| COIL | 240602, 240702 | 241602, 241702 |

All eight RNG seeds are distinct. No `seed_offset` collision was found.

---

## 2. Exact independent numerical recomputation

### Exact policy parity

I compared the actual `freeze_exact_policies_fast` function body against `exact_policy_core_v2.freeze_exact_policies` using the original binary64 calibration utilities and exact rational weights.

\[
16\text{ receivers}\times4\text{ folds}\times(1\text{ midpoint}+9\text{ fixed weights})=640.
\]

The fixed grid was 0.10, 0.15, 0.16, 0.20, 0.23, 0.25, 0.30, 0.35 and 0.40.

| Comparison | Result |
|---|---:|
| Complete policy dictionaries | 640/640 identical |
| Full, Six and D decision SHA-256 comparisons | 1,920/1,920 identical |
| Exact rational conditional-rate strings | 3,840/3,840 identical |
| Persisted midpoint policy records | 64/64 identical |
| Static tie decisions | 64/64 correct |
| Mismatches | **0** |

I also independently reconstructed the H=16 likelihood tables using dynamic programming.

| Statistic | Distinct buckets | Integer-weight mismatches |
|---|---:|---:|
| Full | 289 | 0 |
| Six | 194,769 | 0 |
| D | 33 | 0 |

The R50 rational-tie counterexamples and invalid-midpoint guard passed.

### CSV and JSON reproduction

I independently implemented the mask algebra, switching roots, likelihood-threshold decisions, expected utilities, paired differences and bootstrap aggregation. The bootstrap used the specified `BOOT_SEED=20261230`, 20,000 draws and linear percentile interpolation.

| Recomputed quantity | `max_abs_err` |
|---|---:|
| Acc1 / Acc2 / Acc3 | **0.0** |
| u1 / u2 / u3 | **0.0** |
| g2 / g3 / κ3 | **0.0** |
| Calibration and evaluation roots | **0.0** |
| Calibration midpoints | **0.0** |
| Full − Static | **0.0** |
| Full − BestFixedEval | **0.0** |
| Full − Six | **0.0** |
| D − Static and D/Full | **0.0** |
| Oracle, shuffled and additional JSON metrics | **0.0** |
| All reported bootstrap endpoints | **0.0** |

**Overall `max_abs_err = 0.0`.**

All 48 NPZ arrays, 160 CSV rows, 4,799 numerical CSV cells, 801 categorical/null cells and 1,120 JSON confidence intervals passed.

The available flat artifact is `r51_c1_summary.csv`. There is no separate `r51_c1_cross_arch` file in the audited directory.

**Persistence caveat:** Fixed-grid decision digests are reproducible from the saved calibration utilities, although only midpoint policy digests are serialized. Raw class-score tensors and trained heads are absent. Consequently, the audit establishes exact downstream numerical reproducibility from the saved utilities.

---

## 3. Mandatory scientific amendments

### P1-01 — Q1 is incorrectly declared a complete pass

The [preregistered design, line 36](rounds/R51/R51_RESEARCH_DESIGN.md#L36), explicitly requires the VGGT LearnedAttn 3Way calibration midpoint to enter `[0.20, 0.29]`.

| Q1 requirement | Observed | Result |
|---|---:|---|
| Eliminate cap in ≥3 folds | 4/4 | PASS |
| Mean calMid within [0.20, 0.29] | **0.1712288283** | **FAIL** |
| Improvement ≥0.015 nat | +0.0298617443 | PASS |
| 3Way Full − Static lower CI >0 | +0.0077937409 | PASS |
| Full − BestFixedEval >0 | +0.0145101008 | PASS |

All four individual calibration midpoints also miss the specified interval.

The paired 3Way-minus-2Way improvement is genuine:

\[
+0.029862\ [ +0.025552,\ +0.034272]\ \text{nat}.
\]

However, **the 2Way and 3Way midpoint decision policies are identical on both backbones**. The change operates through calibrated utilities and the applied midpoint.

I isolated these contributions by recombining saved VGGT utilities and midpoint weights.

| Evaluation utilities | Applied 2Way midpoints | Applied 3Way midpoints |
|---|---:|---:|
| 2Way temperatures | −0.015352 | −0.009262 |
| 3Way temperatures | +0.005628 | +0.014510 |

The calibration intervention clearly improves the measured result. It simultaneously changes calibration-object membership, calibration sample size, temperatures and operating weights.

**Required amendment:** Replace “Q1 PASS on BOTH Backbones” and “causal proof” with a qualified calibration-recovery finding. Explicitly record the missed preregistered midpoint criterion.

---

### P1-02 — DINOv2-B's low accuracy and positive utility are mathematically consistent

For `LearnedAttn_3Way`:

| Diagnostic | Result |
|---|---:|
| Acc3 | 3.520833% |
| u3 | +1.175887613 nat |
| Mean NLL | 3.429282573 nat |
| Uniform-reference NLL | 4.605170186 nat |
| Geometric mean true-class probability | 3.241018% |
| Objects with zero top-1 successes | 86/100 |
| Objects with positive u3 | 93/100 |
| Both zero top-1 successes and positive u3 | **79/100** |

The utility definition is

\[
u=\log 100+\mathbb E[\log p_y].
\]

A true-class probability above the uniform 1% reference can produce positive utility even when another class wins the argmax.

The 2Way and 3Way accuracy arrays are **bitwise identical**. Their three-view inverse temperatures change from 100 in every fold to approximately 9.344–9.794. Positive temperature scaling preserves the argmax and substantially changes NLL.

The extreme 2Way calibration utility of 4.604268 nat, close to the theoretical maximum of \(\log100\), provides strong evidence of training-set overconfidence.

[REPORT.md, lines 42 and 55](experiments/R51-C1_threeway_crossdomain_fusion/REPORT.md#L42-L55), transparently discloses the accuracy discrepancy. Its explanation goes beyond the available evidence.

**Required amendment:** Describe attraction toward training prototypes as a plausible mechanism. The saved artifacts contain no wrong-class identities, score distributions or rankings that establish which prototypes received the erroneous predictions. Withdraw the assertion that cross-domain training completely prevents this mechanism.

---

### P1-03 — VGGT temperature saturation materially limits interpretation

The reported saturation counts are correct.

| VGGT receiver | β capped /12 |
|---|---:|
| Frozen_FA / CP / SR | 9 each |
| QualityGate_3Way | 11 |
| QualityGate_COILtoALOI | 11 |
| LearnedAttn_2Way | 12 |
| LearnedAttn_3Way | 0 |
| LearnedAttn_COILtoALOI | 10 |

There are **71/96 capped VGGT fits**.

Three conclusions can be established independently.

1. **Top-1 accuracy is invariant** to increasing the positive inverse-temperature bound.
2. For VGGT LearnedAttn_2Way, further sharpening beyond 100 would worsen evaluation log utility in every fold and cardinality. The identical-head 3Way measurements provide negative secant slopes, and log utility is concave in β.
3. For frozen and cross-domain receivers, the uncapped optimum and resulting switching policies are not identifiable from aggregated utilities.

I additionally tested conservative sensitivity bounds. For \(r\ge1\),

\[
r u_\beta-(r-1)\log100
\le u_{r\beta}\le r u_\beta.
\]

Allowing capped temperatures to rise independently as far as 110 still gives a conservative VGGT LearnedAttn_COILtoALOI-minus-FA three-view utility advantage of at least **+0.644589 nat**, with a paired lower bootstrap endpoint of **+0.364862**.

The smaller QualityGate advantage cannot receive the same guarantee under that relaxation.

**Required amendment:** Scope all utility, curvature, switching and policy conclusions to the bounded temperature protocol. Preserve raw calibration and evaluation scores for a future β-cap sweep. Unbounded sensitivity remains **NOT_RUN**.

---

### P1-04 — The bifurcation is analytically supported, with important qualifications

For the registered `110` split, define

\[
x=U_1,\quad y=U_3-U_2+U_5-U_4,\quad z=U_7-U_6,
\]

where subscripts denote mask indices. Then

\[
K=x-y+z=u_3-3u_2+3u_1,
\]

\[
w_E=\frac{x+3y+9z}{16x},\qquad
w_O=\frac{3x+y+11z}{16x},
\]

\[
w_{\rm mid}=\frac{x+y+5z}{8x},\qquad
w_{\rm hi}-w_{\rm lo}=\frac{|K|}{8x}.
\]

These equations reproduce the stored rational roots exactly.

#### DINOv2-B switching geometry

| Receiver | u3 | K | Mean calMid | Eval midpoint | Eval width |
|---|---:|---:|---:|---:|---:|
| Frozen_FA | 0.920343 | 0.645497 | 0.176060 | 0.179870 | 0.101308 |
| QualityGate_3Way | 1.335110 | 0.299605 | 0.380503 | 0.383532 | 0.047022 |
| QualityGate_COILtoALOI | 1.243616 | 0.385370 | 0.338410 | 0.340728 | 0.060482 |
| LearnedAttn_COILtoALOI | 1.244040 | 0.745029 | 0.212931 | 0.208922 | 0.092107 |

The two cross-domain receivers have nearly matched u3, differing by **0.000424113 nat**.

QualityGate produces 40.30% cross-domain and 53.59% in-domain width compression. LearnedAttn_COILtoALOI retains a substantially wider regime, with 9.08% compression relative to FA.

The geometric difference survives paired resampling. LearnedAttn_COILtoALOI minus QualityGate_COILtoALOI gives:

| Contrast | Estimate | Paired 95% CI |
|---|---:|---:|
| K | +0.359658 | [+0.131196, +0.595633] |
| Eval width | +0.031624 | [+0.019789, +0.049091] |
| Eval midpoint | −0.131806 | [−0.198026, −0.087890] |
| Full − Static gain | +0.005473 | [−0.006596, +0.017999] |
| Full − Six gain | +0.001427 | [+0.000415, +0.002473] |

The reported **+39.27%** Full − Static increase over FA is a correct point estimate. Its paired difference is only

\[
+0.002929\ [-0.002364,\ +0.008468].
\]

The corresponding VGGT increase is supported by a positive paired interval of **+0.009228 [+0.002268, +0.016201]**.

A further concern is fold-level transfer. QualityGate_3Way's applied midpoint falls inside its corresponding evaluation switching interval in **0/4 folds on each backbone**. VGGT QualityGate_3Way fold 0 even reverses the calibration root ordering, with \(K=-0.0146251\).

**Required amendment:** Retain the geometric bifurcation. Qualify the DINO higher-order gain amplification as a point estimate, distinguish calibration and evaluation midpoints, and disclose fold-level transfer failures. VGGT supplies directional replication under substantially different utility levels.

---

### P1-05 — Q3 needs receiver-specific paired tests

The preregistered endpoint requires a positive paired 95% CI for the cross-domain head's u3 improvement over Frozen_FA.

| Cross-domain receiver | Δu3 vs FA | Paired 95% CI | Result |
|---|---:|---:|---|
| DINO QualityGate | +0.323273 | [+0.250860, +0.402000] | PASS |
| DINO LearnedAttn | +0.323697 | **[−0.022534, +0.676325]** | **FAIL** |
| VGGT QualityGate | +0.061717 | [+0.047720, +0.077117] | PASS |
| VGGT LearnedAttn | +1.008615 | [+0.753759, +1.266719] | PASS |

Cross-domain LearnedAttn versus in-domain 3Way Acc3 also requires qualification:

- DINO improves by **20.1875 pp [14.1458, 26.6667]**.
- VGGT improves by **6.1042 pp [−0.5208, 13.0000]**.
- VGGT cross-domain u3 falls by **−0.531616 [−0.788671, −0.269996] nat** relative to in-domain 3Way.

The comparison additionally changes training-set size from 50 to 100 objects, optimizer updates from 180 to 342 per head, and initialization seeds.

**Required amendment:** Report Q3 separately for each receiver. Foreign-domain head training demonstrably transfers, particularly for QualityGate. A general causal advantage of foreign-domain training remains unestablished.

---

### P1-06 — D/Full universality requires exact scope

The independently verified H=16 conditional rates are:

| Policy | P(AAA\|E) | P(AAA\|O) |
|---|---:|---:|
| Full | 0.1011539272 | 0.9157967157 |
| Six | 0.2347943443 | 0.7981874004 |
| D | 0.1402953199 | 0.9344618166 |

At a correctly centered tie, the conditional-rate separation ratio is exactly

\[
\frac{0.9344618166-0.1402953199}
{0.9157967157-0.1011539272}
=97.48646989\%.
\]

The observed 95.3%–98.4% midpoint range is correct for the 14 positive-denominator receivers.

However:

- Six of those 14 Full − Static confidence intervals cross zero.
- Fixed-grid positive-denominator retention ranges from **66.99% to 105.07%**.
- Fourteen fixed-grid rows have positive Full − Static and negative Full − BestFixedEval.
- Six of those fourteen have strictly positive Full − Static confidence intervals.

**Required amendment:** Restrict the analytical universality claim to the centered channel-law identity. Report empirical retention as a conditional ratio with potentially unstable denominators.

---

## 4. Implementation and reporting corrections

### QualityGate singleton identity

The [QualityGate implementation](experiments/R51-C1_threeway_crossdomain_fusion/run_r51_c1.py#L302-L345) correctly preserves the normalized singleton direction mathematically. CPU tests confirmed permutation invariance within floating-point precision and preservation of the arrived-view span.

The actual scoring paths differ in precision. Frozen_FA performs float64 normalization and scoring, while the learned-head path uses float32 normalization and float32-rounded gallery prototypes.

| Singleton comparison against FA | DINO | VGGT |
|---|---:|---:|
| Mean u1 difference | +2.969×10⁻⁹ | +2.918×10⁻⁸ |
| Maximum object-level utility difference | 6.077×10⁻⁸ | 2.635×10⁻⁶ |
| Accuracy difference | 0 | 0 |

I replaced the singleton utilities with the corresponding Frozen_FA values in memory. **All 160 affected policy decisions, digests and rational rates remained identical.** The maximum Full − Static shift was \(1.569\times10^{-8}\) nat.

This is harmless for the reported result, although literal binary equality under Q2 fails.

Additional corrections:

- The pre-normalization weighted sum is convex. The normalized output lies in the positive cone and linear span of the arrived embeddings.
- Actual QualityGate parameter counts are **148,226** and **180,994**. Update stale docstring estimates.
- For two unit views, cosine-to-normalized-mean is identical for both views. The other learned features can still distinguish quality.
- The architecture alone cannot establish immunity to memorization or prove learned occlusion detection.

### REPORT.md numerical and accounting discrepancies

| Location | Required correction |
|---|---|
| DINO FA, SR and both QualityGate u1 | `0.797` → **`0.796`** at three decimal places |
| DINO Frozen_SR u2 | `0.886` → **`0.885`** |
| Matched cross-domain u3 | Describe as equal to three decimals |
| VGGT LearnedAttn_3Way Full − Six multiplier | **7.025× FA**, approximately 6.82× SR. Specify the comparator |
| Peak VRAM | Label as measured extraction peak. Whole-run peak is unverified |
| GPU accounting | Reconcile the declared 28.3246 GPU-min with `QUEUE.json` |

The inspected [QUEUE.json entry](QUEUE.json#L7311-L7320) still lists R51-C1 as `queued`, with a 15 GPU-minute cap and no recorded usage. The report's claim that the failed attempt was already charged is unsupported by that snapshot.

### Statistical scope

The bootstrap correctly reproduces the documented procedure. Its confidence intervals condition on fitted heads, temperatures, frozen policies, and the selected BestFixedEval action. They exclude retraining uncertainty and calibration-selection uncertainty.

BestFixedEval is selected globally across all evaluation objects. It should be described as a retrospective pooled comparator.

---

## 5. Required disposition for `AUDIT_AMENDMENT.md`

Preserve the original numerical artifacts unchanged and record the following binding corrections.

1. **Q1:** Record the missed midpoint criterion alongside the successful calibration recovery.
2. **Q2:** Document mathematical singleton identity and measured floating-point tolerance.
3. **Q3:** Report three successful receiver-specific contrasts and the inconclusive DINO LearnedAttn contrast.
4. **Mechanism:** Treat training-prototype attraction as a hypothesis requiring direct score diagnostics.
5. **Temperature:** Restrict conclusions to bounded β and preserve raw scores in future experiments.
6. **Switching law:** Retain the exact geometric result, disclose fold-level misalignment and qualify amplification significance.
7. **Retention:** Restrict 97.48647% universality to the centered channel-law identity.
8. **Reporting:** Correct rounding, comparator labels, persistence limitations and compute accounting.

**Final disposition — `PASS_WITH_AMENDMENTS`.** Accept the bounded-protocol measurements and exact numerical implementation. Require the scientific amendments before publication or use as evidence for unrestricted generalization claims. The audit provides no authorization to unseal ALOI-CONFIRM.
