# R61-AUDIT-BLIND — Independent Post-Blind Forensic Audit

**Instance C · `semcom-research-lead` · `OBJECTRON-BLIND-EVAL`**  
**Protocol** `R58_PREREG_OBJECTRON_JOINT_v1.6`  
**Audit date** 2026-12-30 UTC  
**Binding verdict — `PASS_WITH_AMENDMENTS`**

The completed one-shot evaluation passes cryptographic custody, frozen-policy replay, numerical recomputation, endpoint adjudication, and supplementary GPU-budget verification. **All four primary endpoints are confirmed. Three of four secondary reversal endpoints are confirmed.**

The amendments concern scientific interpretation and manuscript reporting. In particular, the DINOv2-B O4 result contains a substantial contribution from the failure of a DEV-frozen policy under blind curvature reversal.

| Audit component | Binding finding |
|---|---|
| Cryptographic custody and pre-unseal binding | PASS |
| Cohort membership and zero-overlap verification | PASS |
| Attempt-2 transport reuse | PASS |
| Frozen checkpoint and bitmap integrity | PASS |
| All 200 blind midpoint policy arrays | PASS — `max_abs_err = 0.0` |
| Independent statistical recomputation | PASS — `max_abs_err = 0.0` |
| Primary O1–O4 family | **4/4 CONFIRMED** |
| Secondary ZS1–ZS4 family | **3/4 CONFIRMED** |
| R2A recognition equivalence | **UNESTABLISHED** |
| R2B exact singleton sharing and Theorem 2 | PASS |
| Supplementary GPU authorization | PASS |
| Unqualified mechanism and generalization claims | **AMENDMENTS REQUIRED** |

**Audit boundary.** I used the specified Python environment and overlay, read-only filesystem access, in-memory numerical calculations, and local Git objects. I modified no files, downloaded no data, executed no GPU operations, and performed no blind-image inference or decoding.

---

## 1. Cryptographic chain of custody

### 1.1 Receipt and pre-unseal bindings

I independently recomputed SHA-256 digests from the actual files and compared them with the [run receipt](experiments/R59-BLIND_objectron_joint_eval/run_receipt.json), Attempt-3 lock, [GO-v7 receipt](rounds/R61/reviews/R61_audit_go_v7_codex.json), publication receipt, and frozen manifest.

| Binding | Independently computed SHA-256 | Result |
|---|---|---|
| `bundle_file_sha256` | `121e828062eb3bded9c2df4449a6f3e949ae03821f94f8138b7937abdcfa0402` | PASS |
| `manifest_sha256` | `c38ef7d3fb86b68ab1563e88e1bf0947cf71b2b96f04cca1c628e182ad4437a2` | PASS |
| `go_audit_sha256` | `b551c3ae3f9a909d4a29396572df07b8cbce88ecc84666d2f55ce1dae97a0052` | PASS |
| `publish_receipt_sha256` | `73843294e35962080f9534d32bd39ad1940ec03c145372e21946016ac57db7f6` | PASS |
| `preregistration_sha256` | `6a5217e10f22dbdbf7486be5c6ba72d488eae07403950891b81a1827e7edc27a` | PASS |
| `seq_ids_sha256` | `46124b6db6f43b895d7f9056c3fb46611307beb3042f83a5c5a628cb7b7b9011` | PASS |

The canonical private bundle content digest also matches both internal and public declarations.

`81be435143fe89c13b8cf6b0dbaf9e7e0467c8e332eb97a86a52aa1cc6935bca`

The receipt's `manifest_sha256` binds the **public frozen scientific manifest**. The separate private blind-data manifest has its own independently calculated digest below.

### 1.2 Plan-A publication

| Check | Finding |
|---|---|
| Published commit | `6fb04d41c72179855dbeaf750af7f88cbc8a22aa` |
| `refs/semcom_publish/c_head` | Exact match |
| Parent commit | `4ff9d250898e5a24d0cbc3ed9cd7abf3e0551346` |
| Research commit | `5b736b56b104e1657bd6654c3076aea72fa8ee43` |
| Required published Git blobs | Byte-identical |
| Extended comparison | **20/20 audited files byte-identical** |
| GO authorization | `R61-AUDIT-GO-v7`, `GO`, zero P0/P1 findings |

The extended comparison included the preregistration, evaluator, statistical core, DEV source and numerical artifacts, GO receipt, historical abort receipts, and supplementary authorization.

The observed UTC chronology is consistent with pre-unseal authorization.

| Event | UTC |
|---|---|
| Supplementary authorization | 13:26:56 |
| GO-v7 receipt file timestamp | 13:40:36 |
| Research commit | 13:40:41 |
| Published commit | 13:40:46 |
| Verified publication receipt | 13:40:57 |
| Attempt-3 exclusive lock | 13:42:28 |
| Completed blind manifest | 14:05:24 |
| Completed evaluation | 14:06:29 |

**Evidence limitation.** The publication receipt records `EXACT_MATCH`, and the published evaluator requires a live remote check before lock acquisition. The local publication ref and commit contents are independently verified. The cached remote-tracking ref still points to the parent commit. I did not contact the remote, so the historical live remote observation is supported by the receipt and execution path.

### 1.3 Frozen scientific artifacts

I independently hashed all checkpoints and external implementation artifacts.

| Artifact | Verified |
|---|---:|
| Head checkpoints | 32/32 |
| Head checkpoint bytes | 85,219,750 |
| External backbone artifacts | 5/5 |
| External artifact bytes | 5,372,740,345 |
| Calibration temperature slots | 120/120 |
| Frozen policy entries | 360/360 |
| Individual Full, Six and D bitmaps | 1,080/1,080 |
| DEV rehearsal reference arrays | 80/80 |
| DEV rehearsal policy arrays | 200/200 |

All temperature values are strictly inside the allowed range, with observed extrema **22.02563–1368.90067** against the cap of 5000.

The precise calibration accounting is **108 fitted interior temperatures and 12 shared fixed-\(f_1\) slots**. This distinction should appear in the manuscript.

The independently enumerated \(H=16\) policy tables contain 289 Full likelihood-ratio states, 194,769 Six states, and 33 D states. Every decoded bitmap matched its digest, binary domain, exact rational AAA rates, and DEV decision rule.

The underlying scientific bundle is unchanged across the v3–v7 audit records.

### 1.4 Post-blind artifact fingerprints

These are the independently calculated fingerprints of the completed artifacts.

| Artifact | SHA-256 |
|---|---|
| Attempt-3 lock | `43caa6b39c91f1c4df48f1a935fa4154edb93aec5a9654567003fa46df4172d6` |
| Stage-1 locked cohort | `5b8539c884e18acef4faaa28a08f5441f130a81b382890536766a3830fdc6d24` |
| Blind manifest | `99c060459d191ddf65d62529a22886b032dad987f68d946816a1f9f09a5cd4e9` |
| `per_object_utilities.npz` | `abf055d723aa4079a701851feb1d441b89fc24fd4cdd5b51fcaea43dc3a6c974` |
| `summary.json` | `509a70f91b24d8c33c205110aadc7d3eb8850ebcf3741c1de57697d159fbd780` |
| `run_receipt.json` | `d2395442687a38bbe90f63b36258c8cf2867c71f42c71565b5e08242b6984bba` |

The existing run receipt does not directly contain the NPZ, summary, or complete blind-manifest digests. These independently calculated values should accompany the post-blind archival record.

---

## 2. Cohort integrity and zero-overlap proof

### 2.1 Exact membership

| Category | Count |
|---|---:|
| Bike | 11 |
| Book | 11 |
| Bottle | 11 |
| Camera | 11 |
| Cereal box | 11 |
| Chair | 12 |
| Cup | 11 |
| Laptop | 11 |
| Shoe | 11 |
| **Total** | **100** |

All 100 sequence IDs are unique. The ordered NPZ sequence IDs and categories match the private blind manifest exactly.

| Exclusion or qualification check | Independently verified result |
|---|---:|
| DEV-train overlap | 0/100 |
| DEV-calibration overlap | 0/100 |
| R57 qualification overlap | 0/4 |
| Total unique registered identities across these sets | 304 |
| Overlap with all 216 qualified DEV candidates | 0 |
| Blind/DEV JPEG digest intersection | 0 |
| Every object has nine distinct frame IDs | 100/100 |
| Minimum pairwise angle ≥10° | 100/100 |
| Angular span ≥50° | 100/100 |
| Visibility ≥0.5 | 900/900 |
| Actual cached JPEG digest verification | 900/900 |
| Unique blind JPEG digests | 900 |
| Stage-1 metadata preserved in final manifest | 100/100 |

The actual geometry distribution is as follows.

| Quantity | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Minimum pairwise angle | 10.0726° | 12.4914° | 19.1149° |
| Maximum angular span | 52.7109° | 92.6534° | 132.3301° |

Minimum recorded visibility was 0.5556. Within-category selected sequence ordering agrees with the registered deterministic SHA-256 ranking.

The DEV exclusion-list digests independently match the frozen bundle.

- Train — `2960c2eca2074ae7febac4d3a5d9f351914f03826bcc7ef6942feaa6be347740`
- Calibration — `c6aee494c402a1b9e4734bf2efb76ba0d9ec129baa4a40a3c98926d94d8d6364`

**Qualification limitation.** The retained Stage-1 and final manifests establish the registered geometric thresholds and selected identities. The complete original test indices and raw `.pbdata` responses are unavailable in the retained blind cache. Consequently, independent geometric reconstruction from original poses and exhaustive replay of rejected candidates are outside this evidence set. Sequence-level disjointness is established. Absolute physical-instance uniqueness across differently named videos cannot be established by sequence hashes alone.

### 2.2 Attempt-2 reuse

The [Attempt-2 receipt](experiments/R59-BLIND_objectron_joint_eval/ATTEMPT_2_TRANSPORT_ABORT_RECEIPT.json) and final blind manifest identify exactly the same ten reused directories.

```text
bike__batch-10__9
bike__batch-11__19
bike__batch-1__6
bike__batch-2__18
bike__batch-2__46
bike__batch-4__17
bike__batch-4__25
bike__batch-6__11
bike__batch-8__37
bike__batch-9__24
```

Reconstructing the canonical filename, byte-count, and SHA-256 manifest of those 90 JPEGs produces exactly

`e8cfc0e2141bc63adbb8d75956d607efa211fdb65166a7d556af0cff33760f52`

The ten reused directories contain JPEG timestamps from 10:57:34–11:13:02 UTC. The other 810 JPEGs have timestamps from 13:47:51–14:05:18 UTC.

Both historical locks match their hard-coded digests. Both abort receipts match the Attempt-3 lock and published evaluator. The historical GO, preregistration, and manifest bindings also match their respective earlier Git commits.

**Finding — PASS.** The preserved evidence supports two pre-inference engineering aborts followed by one completed blind evaluation. Historical kernel telemetry remains unavailable.

### 2.3 Legacy holdout custody

I independently verified the following without opening legacy holdout images.

- The R28 ALOI confirmation manifest contains exactly the deterministic ranks 101–200. Its bytes are unchanged from the R55 research record and Plan-A publication.
- The R20 COCO manifest retains exactly 128 unique reserved filenames. Its publication copy differs only by sanitization of `source_dir`. The reservation list is identical.
- All 18 original `clean_locked_holdout` registry entries remain unchanged and retain `influenced_design_or_selection = no`.
- The Objectron evaluator has no execution path requiring these legacy cohorts.

**Custody finding — PASS at the available record and source-code level.** ALOI-CONFIRM remains recorded as `0/1`, COCO as `0/128`, and the historical holdouts as `18/18` sealed. No evidence of access or contamination was found. Universal historical non-access cannot be proven without comprehensive file-access telemetry.

---

## 3. Independent zero-refitting numerical replay

### 3.1 Reconstruction method

I implemented the policy replay independently from the [frozen public manifest](experiments/R58-M12_objectron_dev_lock/frozen_objectron_public_manifest.json) and the archived `__u_ev` arrays.

For mask \(m\), pair \(110\), and frozen weight \(w\),

\[
U_{\mathrm{AAB}}(m)=u_{m\land110}+w\,u_{m\land001},
\]

\[
d_e=\mathbb E_e[u_m-U_{\mathrm{AAB}}(m)].
\]

With frozen rational AAA probabilities \(r_{p,E},r_{p,O}\), the object-level policy utility is

\[
U_p=\frac12\sum_{e\in\{E,O\}}
\left[\mathbb E_e U_{\mathrm{AAB}}+r_{p,e}d_e\right].
\]

No blind parameter fitting, temperature calibration, policy optimization, or checkpoint reselection was performed.

### 3.2 Exact replay errors

| Policy | Arrays | Object-level values | `max_abs_err` |
|---|---:|---:|---:|
| Full | 40 | 4,000 | **0.0** |
| Six | 40 | 4,000 | **0.0** |
| D | 40 | 4,000 | **0.0** |
| Static | 40 | 4,000 | **0.0** |
| Oracle | 40 | 4,000 | **0.0** |
| **Total** | **200** | **20,000** | **0.0** |

A second calculation using fully rational arithmetic throughout the policy expectation differed from the saved binary64 values by at most \(8.881784197001252\times10^{-16}\) nat. This is consistent with floating-point evaluation order.

### 3.3 Statistical verification

The independent implementation used exact dyadic scaling of each paired difference, integer bootstrap multiplicities, exact rational linear quantile interpolation, integer sign-flip sums, and rational Holm adjustment.

| Statistical setting | Verified value |
|---|---:|
| Independent sampling unit | Physical-object sequence |
| Shared cohort size | 100 |
| Sign-flip draws | 100,000 |
| Bootstrap draws | 20,000 |
| Seed for both procedures | 20261259 |
| Primary family | One-sided greater, Holm-4 |
| Reversal family | One-sided less, separate Holm-4 |

The primary and secondary endpoint calculations also cross-check exactly against the published `bifurc_core` implementation.

**All 5,398 scientific result fields in `summary.json` were independently reconstructed with zero discrepancies.** This includes fractional representations, recognition statistics, arm summaries, paired inference, roots, common-weight comparisons, diagnostics, residuals, and concordance. The five remaining fields are cohort identification and runtime metadata, checked separately.

The saved common-grid two-sided permutation diagnostics use 20,000 draws. I reproduced those saved values and separately reran the grid calculations with 100,000 draws. All 96 grid means and confidence intervals are unchanged.

---

## 4. Binding primary endpoint adjudication

All effects are in **mnat**, where \(1\,\mathrm{mnat}=10^{-3}\,\mathrm{nat}\). They measure paired differences in log-utility adaptation.

Each receiver operates at its own DEV-frozen midpoint.

| Endpoint | Blind effect | Paired 95% CI | MME | Raw one-sided \(p\) | Holm-4 \(p\) | Positive / negative | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| O1 — VGGT-L R1 | +3.6642 | [1.6971, 5.6504] | 1.00 | 0.000330 | 0.000660 | 63 / 37 | **CONFIRMED** |
| O2 — DINOv2-B R1 | +3.6479 | [2.1757, 5.1211] | 0.50 | 0.000010 | 0.000040 | 69 / 31 | **CONFIRMED** |
| O3 — VGGT-L R2A | +5.4943 | [1.7957, 9.0852] | 2.00 | 0.002200 | 0.002200 | 63 / 37 | **CONFIRMED** |
| O4 — DINOv2-B R2A | +11.3534 | [6.6703, 15.9215] | 1.50 | 0.000010 | 0.000040 | 67 / 33 | **CONFIRMED** |

Exact Holm-adjusted fractions, in endpoint order, are

\[
\left(
\frac6{9091},
\frac4{100001},
\frac{20}{9091},
\frac4{100001}
\right).
\]

All four satisfy the registered requirements of adjusted \(p\le1/20\), strictly positive bootstrap lower bound, and point estimate at least the registered MME.

**O3 qualification:** Its lower confidence limit of 1.7957 mnat falls below the 2.00-mnat MME. The registered rule tests the point estimate against the MME, so `CONFIRMED` is correct. A claim that the entire O3 interval exceeds the MME would be incorrect.

### DEV-to-blind comparison

| Endpoint | DEV rehearsal | Blind | Change |
|---|---:|---:|---:|
| O1 | +3.3217 | +3.6642 | +0.3425 |
| O2 | +1.9520 | +3.6479 | +1.6959 |
| O3 | +8.0704 | +5.4943 | −2.5761 |
| O4 | +5.4676 | +11.3534 | +5.8858 |

The increase in O4 requires the decomposition in Section 7.

---

## 5. Secondary zero-shot reversal family

The registered hypothesis is `LearnedAttn_COIL − QualityGate_COIL < 0`.

| Endpoint | Blind effect, mnat | Paired 95% CI | Raw \(p_{<}\) | Holm-4 \(p_{<}\) | Reversal |
|---|---:|---:|---:|---:|---|
| ZS1 — VGGT-L L2 | −2.3482 | [−4.0842, −0.6042] | 0.005360 | 0.010720 | **CONFIRMED** |
| ZS2 — DINOv2-B L2 | +0.5409 | [−0.7294, 1.8140] | 0.796372 | 0.796372 | **UNCONFIRMED** |
| ZS3 — VGGT-L Natural | −15.5860 | [−16.6178, −14.5201] | 0.000010 | 0.000040 | **CONFIRMED** |
| ZS4 — DINOv2-B Natural | −0.9721 | [−1.4645, −0.4785] | 0.000040 | 0.000120 | **CONFIRMED** |

Exact adjusted fractions are

\[
\left(
\frac{1072}{100001},
\frac{79638}{100001},
\frac4{100001},
\frac{12}{100001}
\right).
\]

**Binding interpretation — 3/4 secondary reversals confirmed.** The statement that zero-shot studio-to-real reversal universally replicates across both backbones and both regimes is unsupported.

---

## 6. Recognition balance and attribution ceiling

### 6.1 R2A DEV selection

Reapplying the registered eligibility filter to all 20 candidates per backbone confirms the following.

| Backbone | Accuracy-match eligible | Selected checkpoint |
|---|---:|---|
| VGGT-L | 0/20 | `ep16_lam2.0_dp0.10` |
| DINOv2-B | 0/20 | `ep18_lam2.0_dp0.10` |

Both selections agree with the deterministic contrast-preserving lexicographic rule.

The checkpoint storage and architecture declarations support the registered parameter equality within R2A, with 1,052,930 parameters per VGGT-L arm and 921,602 per DINOv2-B arm.

### 6.2 Blind recognition balance

All differences are AllView minus MVOnly.

| Diagnostic | VGGT-L | DINOv2-B |
|---|---:|---:|
| ΔAcc3, pp | −1.50 [−8.50, 5.25] | −6.00 [−11.75, −0.25] |
| Δu3, nat | −0.0775 [−0.2414, 0.0810] | −0.2570 [−0.4269, −0.0863] |
| ΔAcc1, pp | +5.9167 [−3.5833, 15.6667] | +7.4167 [0.1667, 14.5000] |
| Δu1, nat | +0.8630 [0.4365, 1.2969] | +0.7289 [0.3742, 1.0774] |
| Balance cell | `DIAG_TIGHT_POINT_BALANCE` | `DIAG_CONSERVATIVE_MV_HIGHER` |

The mutually exclusive partition is implemented and adjudicated correctly.

**Both arms remain `UNMATCHED_SENSITIVITY_ARM (DEV_MATCH_TARGET_UNMET)`.**

VGGT-L has close three-view point estimates with broad uncertainty. DINOv2-B AllView has materially lower three-view recognition by both metrics, despite its positive adaptation contrast.

This weakens an explanation based exclusively on higher AllView three-view recognition. It does not isolate the causal effect of single-view allocation because checkpoint training, calibration, multi-view behavior, and policy transfer remain potential contributors.

### 6.3 Blind switching geometry

| Backbone | Receiver | \(w_{\rm mid}^{dev}\) | \(K_{\rm blind}\) | \(W_{\rm blind}\) | \(w_{\rm mid}^{blind}\) | Full−Six, mnat |
|---|---|---:|---:|---:|---:|---:|
| VGGT-L | LearnedAttn_OBJ | .17515 | +2.00780 | .09655 | .18917 | +7.7361 |
| VGGT-L | QualityGate_OBJ | .17472 | +1.13195 | .08269 | .22894 | +4.0719 |
| VGGT-L | AllView | .18278 | +2.03194 | .09867 | .18415 | +7.9628 |
| VGGT-L | MVOnly | .30421 | −.71131 | .05196 | .35145 | +2.4685 |
| DINOv2-B | LearnedAttn_OBJ | .22230 | +1.50205 | .08938 | .22472 | +5.8763 |
| DINOv2-B | QualityGate_OBJ | .24411 | +.63601 | .06206 | .29640 | +2.2284 |
| DINOv2-B | AllView | .22408 | +1.47408 | .09167 | .21595 | +5.8524 |
| DINOv2-B | MVOnly | .29447 | −1.17845 | .11499 | .46483 | −5.5010 |

Paired geometry contrasts reproduce as follows.

| Endpoint | ΔK [95% CI] | ΔW [95% CI] | Δmidpoint [95% CI] |
|---|---|---|---|
| O1 | +.87585 [.41473, 1.34255] | +.01386 [.00056, .03061] | −.03977 [−.08264, −.00412] |
| O2 | +.86604 [.52677, 1.20475] | +.02731 [.00937, .05056] | −.07168 [−.13778, −.02058] |
| O3 | +2.74326 [1.50104, 4.01195] | +.04671 [−.07138, .09647] | −.16730 [−.29955, −.07942] |
| O4 | +2.65253 [1.61217, 3.66794] | −.02332 [−.18151, .07552] | −.24887 [−.44973, −.12300] |

The R2A unsigned-width differences have intervals crossing zero on both backbones. **Larger adaptation in O3/O4 does not establish larger intrinsic switching-band width.**

---

## 7. Crucial forensic finding — DINOv2-B MVOnly polarity reversal

### 7.1 The curvature sign flip is real

For the pair-aligned quantities,

\[
a=u_{001},\qquad
b=\frac{(u_{101}-u_{100})+(u_{011}-u_{010})}{2},
\qquad c=u_{111}-u_{110},
\]

\[
K=a-2b+c.
\]

Independent recomputation gives

| Quantity | DEV | Blind |
|---|---:|---:|
| \(a\) | 1.887413 | 1.281024 |
| \(b\) | .892092 | 1.315001 |
| \(c\) | .154932 | .170523 |
| \(K\) | **+.258160** | **−1.178455** |
| \(w_E\) | .285919 | .522323 |
| \(w_O\) | .303016 | .407332 |
| \(w_{\rm mid}\) | .294468 | .464828 |
| Width | .017097 | .114991 |

The singleton utility decreased by approximately 0.6064 nat, while the second-view increment increased by approximately 0.4229 nat. Together they account for almost the entire curvature reversal.

The frozen DEV midpoint was inside the DEV switching band. On blind utilities, it lies **below both switching roots**.

At that frozen weight,

\[
d_E=+145.9442\ \mathrm{mnat},\qquad
d_O=+72.2908\ \mathrm{mnat}.
\]

AAA is preferable in both environments. Its advantage is now larger in \(E\), while the positive-\(K\) DEV policy preferentially allocates AAA to \(O\).

### 7.2 Exact frozen decision-rate mechanism

| Policy | \(P(\mathrm{AAA}\mid E)\) | \(P(\mathrm{AAA}\mid O)\) |
|---|---:|---:|
| Full | .10115393 | .91579672 |
| Six | .23479434 | .79818740 |
| Full−Six | −.13364042 | +.11760932 |

The transferred Full policy is more strongly oriented toward the environment with the smaller blind AAA advantage.

The observed result follows directly.

\[
F-6
=\frac12(\Delta r_Ed_E+\Delta r_Od_O)
=-5.50098753\ \mathrm{mnat}.
\]

Its paired bootstrap 95% CI is **[−9.9134, −1.0121] mnat**.

This is a genuine frozen-policy transfer failure. It is consistent with the registered zero-refitting requirement and provides no evidence of a replay implementation error.

### 7.3 Separating curvature polarity from midpoint displacement

The exact decomposition is

\[
F-6=
\underbrace{
\frac{(\Delta r_E+\Delta r_O)a(w_{\rm mid}^{blind}-w)}4
}_{\text{operating-weight displacement}}
+
\underbrace{
\frac{(\Delta r_O-\Delta r_E)K_{\rm blind}}{64}
}_{\text{curvature-dependent term}}.
\]

All entries below are in mnat.

| Receiver and weight | Displacement | Curvature term | Total Full−Six |
|---|---:|---:|---:|
| DINOv2-B MVOnly, DEV midpoint | −0.874637 | **−4.626351** | **−5.500988** |
| DINOv2-B AllView, DEV midpoint | +0.065483 | +5.786907 | +5.852389 |
| DINOv2-B MVOnly, \(w=.30\) | +18.082373 | −6.326620 | +11.755753 |
| DINOv2-B AllView, \(w=.30\) | 0 | 0 | 0 |

At the DEV midpoint, the negative curvature term accounts for **84.10% of MVOnly's negative Full−Six value**. The remaining 15.90% comes from the operating-weight displacement term.

### 7.4 How much of O4 comes from the failed comparator?

The observed O4 endpoint is exactly

\[
\begin{aligned}
O4
&=5.85238931-(-5.50098753)\\
&=\boxed{11.35337684\ \mathrm{mnat}}.
\end{aligned}
\]

| Arithmetic contribution | mnat | Share of O4 |
|---|---:|---:|
| Positive AllView adaptation | +5.852389 | 51.55% |
| Negative MVOnly adaptation | +5.500988 | 48.45% |
| **Total** | **+11.353377** | **100%** |

Within the latter contribution, the curvature-dependent penalty supplies 4.626351 mnat, equivalent to 40.75% of the observed O4 contrast.

**Mandatory manuscript framing:** Almost half the observed O4 contrast comes from negative transferred MVOnly adaptation. Reporting the entire 11.3534 mnat as an intrinsic positive adaptation benefit of single-view enhancement would materially exaggerate the mechanism evidence.

### 7.5 Post-hoc counterfactual diagnostics

**The following calculations are exploratory and cannot replace the preregistered endpoint.** They use blind information solely to diagnose the failure mechanism.

| Counterfactual | MVOnly Full−Six | AllView−MVOnly |
|---|---:|---:|
| Registered frozen policies | −5.5010 | **+11.3534** |
| Replace MVOnly's aggregate gain by its absolute magnitude | +5.5010 | +0.3514 |
| Swap MVOnly's \(E/O\) Full and Six rates, preserving their individual sums | +3.7517 | +2.1007 |
| Both receivers at their own blind midpoint with aligned polarity | +4.6264 | +1.1606 |

The rate-swap diagnostic isolates the orientation change while preserving midpoint displacement. Its hypothetical contrast has a paired bootstrap interval of **[−1.1648, +5.3759] mnat**.

The magnitude-only diagnostic gives **+0.3514 [−4.0496, +4.7971] mnat** under the corresponding fixed sign-flip calculation.

The blind-midpoint theoretical Oracle gains are

\[
G^*_{\rm AllView}=23.0325\ \mathrm{mnat},\qquad
G^*_{\rm MVOnly}=18.4134\ \mathrm{mnat}.
\]

Their difference is only 4.6191 mnat. Applying the centered Full–Six total-variation difference gives the 1.1606-mnat diagnostic above.

These calculations demonstrate substantial sensitivity of O4 to policy orientation and operating-point transfer. They do not justify blind-informed deployment or a revised confirmatory test.

### 7.6 Why the common-weight R2A contrast reverses at \(w=.30\)

The distinction between the individual arm and the contrast is essential.

| DINOv2-B, \(w=.30\) | Full−Six, mnat |
|---|---:|
| AllView | 0.000000 |
| MVOnly | **+11.755753** |
| AllView−MVOnly | **−11.755753** |

The paired contrast interval is **[−19.7628, −3.6109] mnat**.

At this weight, the frozen MVOnly probabilities become

- Full — \((.0285324,.7737156)\)
- Six — \((.0290500,.4306446)\)

Full now makes appreciably more AAA decisions in \(O\), where AAA still has positive blind utility advantage. The +18.0824-mnat displacement contribution overwhelms the −6.3266-mnat curvature contribution.

AllView's frozen policies select AAB throughout, giving zero Full−Six.

Thus the common-weight reversal is fully explained by the frozen decision rates and changed blind action advantages.

---

## 8. Negative curvature and global supermodularity

I independently constructed per-object third-order differences

\[
K_j=u_{001,j}+u_{010,j}+u_{100,j}
-u_{011,j}-u_{101,j}-u_{110,j}+u_{111,j}.
\]

The exact integer-multiplicity bootstrap and authoritative core agree.

| MVOnly L2 | VGGT-L | DINOv2-B |
|---|---:|---:|
| DEV \(K\) | −0.277995 | +0.258160 |
| Blind \(K\) | **−0.711312** | **−1.178455** |
| Bootstrap 95% CI | [−1.868907, +0.408816] | **[−2.153929, −0.186155]** |
| One-sided \(p_{K<0}\) | 0.116409 | 0.010750 |
| Two-sided \(p\) | 0.234028 | 0.021230 |
| Negative-\(K\) objects | 48/100 | 61/100 |
| \(w_E>w_O\) at the empirical mean | Yes | Yes |
| Interval excludes zero | **No** | **Yes** |

The preregistered VGGT-L negative-curvature diagnostic preserves its negative point estimate while retaining substantial uncertainty.

The DINOv2-B result provides stronger out-of-sample evidence of negative curvature. Its negative-\(K\) significance is an unadjusted diagnostic finding, with the DEV-to-blind sign reversal receiving post-hoc investigation.

### Global supermodularity remains refuted

| MVOnly L2 | \(u(1)\) | \(u(2)\) | \(u(3)\) | \(u(1)+u(2)\) |
|---|---:|---:|---:|---:|
| VGGT-L | 1.71118 | 2.97889 | 3.09182 | **4.69007** |
| DINOv2-B | 1.28102 | 2.59602 | 2.76655 | **3.87705** |

For disjoint masks \(001\) and \(110\), supermodularity requires \(u_{111}\ge u_{001}+u_{110}\) because \(u_0=0\).

Both empirical utility functions violate this necessary inequality. The corresponding deficits are −1.59826 and −1.11050 nat, respectively. All three singleton/complementary-pair partitions produce the same conclusion.

**Negative third-order curvature establishes reversed switching-root ordering under the stated slope conditions. It does not establish global supermodularity.**

---

## 9. QualityGate and ZS2 failure modes

### 9.1 Why QualityGate_OBJ loses to Static while beating Six

| L2 diagnostic | VGGT-L | DINOv2-B |
|---|---:|---:|
| DEV midpoint | .174716 | .244112 |
| Blind root \(w_E\) | .187593 | .265374 |
| Blind root \(w_O\) | .270281 | .327435 |
| Blind \(d_E\), mnat | +11.0173 | +13.6183 |
| Blind \(d_O\), mnat | +81.7642 | +53.3691 |
| Full−Static, mnat | **−8.3938** | **−8.3673** |
| Six−Static, mnat | −12.4658 | −10.5957 |
| Full−Six, mnat | **+4.0719** | **+2.2284** |

The frozen midpoint lies below both blind roots on each backbone. AAA is preferable in both environments, and the DEV midpoint tie rule selected AAA as Static.

Both adaptive policies sometimes choose the inferior AAB action. Full incurs a smaller loss than Six.

The identity is exact.

\[
F-6=(F-\mathrm{Static})-(6-\mathrm{Static}).
\]

The Full−Static intervals are [−23.7876, 7.0010] and [−28.3730, 11.3090] mnat. Both include zero, so the negative point estimates should be reported without claiming a statistically established static advantage.

The positive Full−Six advantage remains significant at the individual-arm descriptive level.

### 9.2 Why ZS2 did not reverse

On DINOv2-B L2, the DEV curvature ordering changed out of sample.

| Quantity | LearnedAttn_COIL | QualityGate_COIL |
|---|---:|---:|
| DEV \(K\) | 1.06394 | 1.50422 |
| Blind \(K\) | 1.13551 | 1.03357 |
| Blind Acc3 | 41.00% | 29.75% |
| Blind \(u_3\), nat | 2.27592 | 1.60409 |
| Blind Full−Six, mnat | 4.52361 | 3.98270 |

DEV \(\Delta K=-0.44028\) changed to blind \(\Delta K=+0.10194\), with a paired blind interval of [−0.19875, +0.40555].

The exact adaptation decomposition gives approximately

\[
ZS2=(4.45775-4.05758)+(0.06586+0.07488)
=+0.54091\ \mathrm{mnat}.
\]

Both receivers retain positive curvature. LearnedAttn_COIL's curvature-dependent advantage and the terms from midpoint displacement jointly produce the small positive effect.

This is an uncertain failure of the predicted reversal. There is insufficient evidence for a positive opposite-direction effect.

---

## 10. R2B exact-Iso-1V and Theorem 2

All singleton mask columns \(001,010,100\) were compared object by object against `R2B_Fix1V_FA`, across both backbones, both corruption regimes, and both alternative heads.

\[
\boxed{\max|\Delta\mathrm{Acc1}|=0.0},
\qquad
\boxed{\max|\Delta u_1|=0.0}.
\]

The shared singleton temperatures also match exactly.

### Theorem 2 residuals

| Backbone | Regime | Alternative vs FA | \(dK_{\rm err}\) | \(dW_{\rm signed,err}\) | \(dw_{\rm mid,err}\) |
|---|---|---|---:|---:|---:|
| VGGT-L | L2 | QG | 0 | 3.296e−17 | 3.469e−18 |
| VGGT-L | L2 | Attn | 0 | 8.674e−18 | 1.214e−17 |
| DINOv2-B | L2 | QG | 0 | 3.112e−17 | 1.952e−18 |
| DINOv2-B | L2 | Attn | 0 | 3.469e−18 | 1.388e−17 |
| VGGT-L | Natural | QG | 0 | 1.328e−17 | 6.072e−18 |
| VGGT-L | Natural | Attn | 0 | 1.434e−17 | 9.541e−18 |
| DINOv2-B | Natural | QG | 0 | 1.476e−17 | 4.703e−18 |
| DINOv2-B | Natural | Attn | 0 | 4.770e−18 | 1.431e−17 |

The maximum recorded binary64 residual is **\(3.2959746043559335\times10^{-17}\)**. All three identities have exactly zero residual under independent rational arithmetic.

### Three-view differences remain present

| Backbone | Regime | Alternative | ΔAcc3, pp | Δu3, nat |
|---|---|---|---:|---:|
| VGGT-L | L2 | QG | +1.25 | −.06246 |
| VGGT-L | L2 | Attn | +2.50 | −.11377 |
| DINOv2-B | L2 | QG | +.50 | −.00954 |
| DINOv2-B | L2 | Attn | −3.50 | −.21912 |
| VGGT-L | Natural | QG | +1.00 | −.03049 |
| VGGT-L | Natural | Attn | −1.00 | −.00272 |
| DINOv2-B | Natural | QG | 0.00 | +.00105 |
| DINOv2-B | Natural | Attn | −2.00 | −.05418 |

**Interpretive boundary.** The singleton equality is enforced by shared scoring and calibration in the evaluator. Theorem 2 verification establishes algebraic consistency under that intervention. It does not establish an independently discovered empirical law or matched multi-view capability.

---

## 11. Cross-backbone concordance

The same 100 paired object differences were used on both backbones.

| Contrast | Both positive | Opposite signs | Both nonpositive | Pearson \(r\) |
|---|---:|---:|---:|---:|
| R1 | 52 | 28 | 20 | **+.361433** |
| R2A | 37 | 56 | 7 | **−.387875** |

The R2A result is especially important. Both aggregate means are positive and confirmed, yet **56% of objects have opposite effect signs across backbones**.

The manuscript must distinguish aggregate replication from object-level concordance. The two backbones cannot be treated as 200 independent observations.

---

## 12. Common operating-weight grid

All eight registered weights, three contrasts, two backbones, and both regimes were reconstructed. The complete 96-cell comparison matched the archived grid.

### 12.1 Primary L2 grid

Each entry gives \(\Delta(\mathrm{Full}-\mathrm{Six})\) in mnat with paired 95% CI.

| Backbone | \(w\) | R1 in-domain | R2A | R1 zero-shot |
|---|---:|---:|---:|---:|
| VGGT-L | .15 | +6.694 [.860, 12.437] | +3.391 [−1.047, 7.616] | −1.411 [−5.220, 2.396] |
| VGGT-L | .18 | +2.251 [.771, 3.837] | +7.878 [6.435, 9.289] | −3.240 [−6.569, .122] |
| VGGT-L | .20 | −1.411 [−5.209, 2.552] | +6.837 [5.129, 8.632] | −2.456 [−7.766, 2.920] |
| VGGT-L | .25 | 0 | 0 | 0 |
| VGGT-L | .30 | 0 | +2.727 [−3.301, 8.884] | 0 |
| DINOv2-B | .15 | 0 | 0 | 0 |
| DINOv2-B | .18 | −.090 [−4.579, 4.334] | +.864 [−1.386, 3.066] | −.381 [−5.885, 5.267] |
| DINOv2-B | .20 | +3.626 [−.573, 7.730] | +5.029 [.897, 9.084] | −2.939 [−5.938, .115] |
| DINOv2-B | .25 | −.609 [−4.233, 3.100] | +2.079 [−1.209, 5.459] | +1.180 [−4.045, 6.278] |
| DINOv2-B | .30 | 0 | **−11.756 [−19.763, −3.611]** | 0 |

At \(w=.10,.34,.40\), all three L2 adaptation contrasts are exactly zero on both backbones.

### 12.2 Absolute Full-policy utility differences

These are \(\Delta U_{\rm Full}\) in **nat** at identical operating weights.

| Backbone | \(w\) | R1 | R2A | Zero-shot |
|---|---:|---:|---:|---:|
| VGGT-L | .15 | +.62212 | +.12916 | −.72498 |
| VGGT-L | .18 | +.63083 | +.14639 | −.73124 |
| VGGT-L | .20 | +.63708 | +.15965 | −.73585 |
| VGGT-L | .25 | +.66534 | +.20789 | −.75441 |
| VGGT-L | .30 | +.68755 | +.28255 | −.77757 |
| DINOv2-B | .15 | +.54877 | +.01117 | +.41473 |
| DINOv2-B | .18 | +.54862 | +.01228 | +.41476 |
| DINOv2-B | .20 | +.55587 | +.02217 | +.40970 |
| DINOv2-B | .25 | +.58934 | +.04877 | +.41343 |
| DINOv2-B | .30 | +.62554 | +.17258 | +.42084 |

At DINOv2-B \(w=.30\), R2A's adaptation contrast is −11.756 mnat while its absolute Full-policy utility difference remains +0.17258 nat.

This establishes that relative information value and absolute receiver utility answer different scientific questions.

### 12.3 Natural regime

| Backbone | Frozen FA Acc1 / Acc3 | In-domain R1, mnat | R2A, mnat | Zero-shot, mnat |
|---|---|---:|---:|---:|
| VGGT-L | 98.33% / 100% | −2.5134 | −7.4436 | −15.5860 |
| DINOv2-B | 98.33% / 99% | −.6727 | −.3375 | −.9721 |

The clean-scene regime again exhibits near-saturation. The in-domain R1 ordering reverses on both backbones.

At common clean-scene weights, the R1 / R2A / zero-shot contrasts are

| Backbone | \(w=.15\) | \(w=.18\) | \(w=.20\) |
|---|---|---|---|
| VGGT-L | −1.163 / +2.614 / −12.017 | +.813 / +6.452 / −2.049 | 0 / 0 / −.369 |
| DINOv2-B | +1.458 / +.107 / −.210 | +3.504 / +.504 / +.290 | 0 / 0 / 0 |

All Natural adaptation contrasts vanish at the registered weights from .25 through .40.

The confirmed in-domain result is specific to the registered degraded Objectron-L2 regime.

---

## 13. Policy hierarchy, Oracle, and D retention

The following table summarizes the principal blind L2 policy comparisons in mnat.

| Backbone | Receiver | Full−Six | Full−Static | D−Static | Oracle−Static | D retention |
|---|---|---:|---:|---:|---:|---:|
| VGGT-L | LearnedAttn_OBJ | 7.736 | 16.602 | 16.486 | 22.263 | 99.30% |
| VGGT-L | QualityGate_OBJ | 4.072 | −8.394 | −7.415 | −5.509 | Undefined |
| VGGT-L | AllView | 7.963 | 24.996 | 24.396 | 30.865 | 97.60% |
| VGGT-L | MVOnly | 2.468 | −10.814 | −9.873 | −9.096 | Undefined |
| DINOv2-B | LearnedAttn_OBJ | 5.876 | 17.868 | 17.461 | 22.197 | 97.72% |
| DINOv2-B | QualityGate_OBJ | 2.228 | −8.367 | −7.603 | −6.809 | Undefined |
| DINOv2-B | AllView | 5.852 | 22.779 | 22.071 | 27.117 | 96.89% |
| DINOv2-B | MVOnly | −5.501 | −68.634 | −65.103 | −72.972 | Undefined |

The evaluator correctly suppresses D-retention ratios whenever Full−Static is nonpositive. This occurs for four of the 40 receiver/regime combinations.

Several other transferred policies produce retention above 100%. Consequently, the theoretical centered total-variation retention and empirical frozen-policy utility retention require separate reporting.

The persisted `oracle` is a **DEV-frozen environment-informed policy**. Its blind utility can fall below Static or Full under transfer. The blind-optimal theoretical Oracle is a distinct diagnostic quantity and must be labeled accordingly.

---

## 14. GPU budget ledger verification

The [supplementary authorization](experiments/R59-BLIND_objectron_joint_eval/r61_gpu_authorization_amendment.json) grants exactly 2.0000 A800 GPU-min under `C-R61-OBJ-BLIND-01`.

| Quantity | Verified value |
|---|---:|
| Pre-Attempt-3 supplementary consumption | 0.0000 GPU-min |
| Stage-1/2 streaming wall | 1,375.92 s |
| Inner evaluation wall | 64.37 s |
| Complete CUDA-phase wall | **64.54 s** |
| Billed GPU minutes | **1.0757** |
| Authorized GPU minutes | **2.0000** |
| Remaining | **0.9243** |
| Remaining seconds | 55.46 |
| Budget utilization | 53.78% |
| Recorded peak VRAM | **1.800 GiB** |
| CUDA-failure billing receipts | **0** |

Independent arithmetic gives

\[
64.54/60=1.0756666667\ \mathrm{GPU\!-\!min},
\]

\[
2-64.54/60=0.9243333333\ \mathrm{GPU\!-\!min}.
\]

The lock-to-manifest filesystem timestamp difference is 1,375.9227 seconds. The manifest-to-completion difference is approximately 64.5583 seconds, corroborating the reported phases.

The evaluator defers CUDA initialization until after streaming and covers the CUDA phase with `except BaseException` failure billing.

### Historical ledger preservation

| Historical ledger | GPU-min |
|---|---:|
| R1–R53 locked | 359.9268 / 360 |
| R54–R57 | 17.5874 |
| R58 billed runs | 10.2047 |
| R54–R60 active subtotal | 27.7921 |
| Three idle-context abort charges | 34.8334 |
| Historical conservative total | **62.6255 / 60** |
| Historical conservative overrun | **2.6255** |

The aborts total exactly 2,090 seconds, or 34.833333 minutes. The archived 34.8334 represents summation of the individually rounded charges.

The historical overrun remains preserved. The separate R61 grant covers the completed execution without resetting that historical ledger.

**Measurement qualification.** The 64.54-second figure is CUDA-phase wall time, including initialization and associated host-side work. The recorded 1.80 GiB comes from the evaluator's PyTorch backbone-extraction peak measurement. Independent device-wide telemetry was unavailable.

**Budget verdict — PASS.** The remaining 0.9243 GPU-min does not authorize a second blind execution.

---

## 15. Required manuscript amendments

### P0 — Evaluation-invalidating defects

**None identified.**

No discrepancy was found in frozen scientific bindings, retained cohort membership, midpoint replay, endpoint inference, rational adjudication, or authorized billing.

### P1 — Required scientific corrections before publication

1. **Report the completed blind evaluation.** The present Abstract, Section VII, limitations, conclusion, Appendix C, `STATUS.md`, and `DATASETS.csv` retain pre-unseal `NOT_RUN` language. Preserve the historical blocker receipt and identify its subsequent supersession.

2. **Disclose the O4 decomposition prominently.** Report +5.8524 mnat for AllView and −5.5010 mnat for MVOnly. Approximately 48.45% of the observed contrast arises from the negative comparator.

3. **Retain the unmatched sensitivity ceiling.** Neither R2A pair achieved formal DEV equivalence. VGGT-L exhibits tight blind point balance. DINOv2-B exhibits superior MVOnly three-view recognition.

4. **Report the common-weight reversal.** DINOv2-B R2A reaches −11.7558 mnat at \(w=.30\), alongside +0.17258 nat absolute Full-policy utility difference.

5. **Report all four zero-shot outcomes.** ZS2 fails the reversal hypothesis. Natural and L2 results must remain separately identified.

6. **Report negative curvature with uncertainty.** VGGT-L's interval includes zero. DINOv2-B's interval excludes zero. Both violate a necessary global-supermodularity inequality.

7. **Disclose object-level disagreement.** R2A has 56 opposite-sign objects and \(r=-.3879\) across backbones, despite positive aggregate means.

8. **Separate the registered estimand from alternative performance measures.** Full−Six, Full−Static, absolute Full utility, recognition accuracy, algebraic switching width, and blind-optimal Oracle value are distinct quantities.

### P2 — Reproducibility and terminology

- Publish the completed numerical artifact hashes and lightweight results with the post-blind report.
- Retain the original preregistration, frozen bundle, historical abort evidence, and GO receipts unchanged.
- State that the four L2 degradation seeds are averaged within each object.
- Describe Objectron as a handheld walk-around proxy for distributed views. The evaluation does not establish synchronized multi-camera hardware performance.
- Label the counterfactual policy calculations as post-hoc diagnostics throughout.
- Keep the 100 shared physical-object sequences as the statistical unit.

---

## 16. Recommended Abstract wording

> On a preregistered one-shot evaluation of 100 unseen Google Objectron sequences under controlled visual degradation, in-domain learned attention increased Full-versus-Six log-utility adaptation over quality gating by 3.66 and 3.65 mnat across two backbones. Equal-parameter receiver contrasts yielded 5.49 and 11.35 mnat, with all four primary endpoints surviving Holm correction. Three-view recognition equivalence remained unestablished. The larger equal-parameter contrast included a negative transferred comparator gain following curvature reversal, and the ordering reversed at a common operating weight. Three of four secondary zero-shot reversal predictions were confirmed. Exact singleton-sharing interventions satisfied the predicted switching-geometry identities to numerical precision.

## Final binding disposition

**`R61-AUDIT-BLIND = PASS_WITH_AMENDMENTS`**

The completed `OBJECTRON-BLIND-EVAL` is numerically reproducible and valid for reporting under its registered estimands.

- **Blind evaluation consumption:** `1/1 COMPLETED`
- **Primary confirmation:** `4/4`
- **Secondary reversal confirmation:** `3/4`
- **Frozen midpoint replay:** `max_abs_err = 0.0`
- **Scientific summary reconstruction:** `max_abs_err = 0.0`
- **R2A mechanism attribution:** `UNMATCHED_SENSITIVITY_ARM`
- **GPU billing:** `1.0757 / 2.0000 GPU-min`
- **Blind re-execution:** prohibited by the completed one-shot protocol

The strongest defensible result is the replicated positive receiver-specific frozen-policy adaptation contrast under degraded real-scene evaluation. The curvature reversal, common-weight reversals, and cross-backbone disagreement constitute substantive scientific findings that should remain visible in the main manuscript.
