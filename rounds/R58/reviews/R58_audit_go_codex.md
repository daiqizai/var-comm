# R58-AUDIT-GO — Independent pre-unseal audit

**Binding verdict — `NO-GO`**

**Keep `OBJECTRON-BLIND-EVAL` sealed.** The frozen numerical artifacts reproduce successfully. Three blocking protocol defects remain in cohort qualification, authorization enforcement, and R2A statistical attribution.

This audit was read-only. No files were modified, no network data were downloaded, no GPU evaluation was launched, and no sealed holdout was accessed.

## 1. Physical absence and holdout custody

**PASS — P0 custody checks.**

Both designated paths returned `ENOENT` on initial and final inspection.

| Verification | Independent result |
|---|---:|
| R59 blind-test cache | Absent |
| Attempt-1 exclusive lock | Absent |
| Official DEV manifest | `OFFICIAL_OBJECTRON_TRAIN_ONLY` |
| Qualified DEV sequences | 216 |
| DEV-train / DEV-calib | 100 / 100 |
| Unique selected sequence IDs | 200 |
| Train–calib overlap | 0 |
| R57 qualification overlap | 0 |
| Verified DEV JPEG hashes | 1,944 / 1,944 |
| Duplicate DEV JPEG hashes | 0 |

I independently reconstructed the deterministic stratified split and matched both ordered sequence-list hashes against the bundle and public manifest.

| Angular statistic | DEV-train | DEV-calib |
|---|---:|---:|
| Median minimum separation | 12.86915° | 12.72905° |
| Median span | 91.94660° | 92.73440° |
| Minimum separation | 10.0032° | 10.1311° |
| Minimum span | 61.4058° | 53.6720° |

The designated blind cache contains zero bytes because it does not exist. This establishes current path-level custody. Historical absence across every possible storage location cannot be established from these checks alone.

## 2. Cryptographic freeze and evaluator integrity

### 2.1 Frozen artifacts

**PASS — All requested cryptographic checks.**

| Artifact | SHA-256 |
|---|---|
| Preregistration | `f1afe5a30b150a0f6f829439f0eb2947224e541a5fef24a1d2e6d63ec1a19858` |
| Public manifest | `25e36bf0282caa0f8226d8a8f8bb185b1bbf589dee8b0f5038d778fb68f2c38d` |
| Private bundle file | `8a49062dae1f91d958d59258dfdcb9ab6b9f3d497e8daa8271bf10d7a28f9b3b` |
| Canonical bundle payload | `dbb5888b165bd142073eac1f3a5c06f18e8fb5ca5f29c5e13e9d2611af8da91f` |

- All 32 checkpoint SHA-256 hashes and byte lengths match, comprising four R54 and 28 R58 checkpoints totaling 85,219,750 bytes.
- The four COIL checkpoints also match the historical R54 v2 manifest.
- All 40 receiver configurations match their public metadata.
- All 120 beta entries passed, comprising 108 `interior` and 12 `shared_fixed_f1` entries. The observed range is 22.02562965–1368.90067139, with **zero boundary hits**.
- All 360 policy entries passed independent decompression, binary-domain checks, SHA-256 verification, exact-rate reconstruction, and independent DEV decision recomputation.

Independent integer enumeration reproduced the following horizon statistics.

| Policy | States | Total variation |
|---|---:|---:|
| Full | 289 | 0.8146427884534628 |
| Six | 194,769 | 0.5633930561228133 |
| D | 33 | 0.7941664966466960 |

### 2.2 Evaluator inspection

I inspected all 1,041 lines of `eval_objectron_blind.py` and the relevant imported numerical routines.

| Requirement | Result |
|---|---|
| Frozen beta consumption | PASS |
| Frozen policy consumption without re-solving | PASS |
| R49 Gate-C immunity | PASS |
| Mandatory confirmation and preregistration arguments | PASS |
| Atomic exclusive lock before test streaming | PASS |
| Rank-preserving parallel iteration | PASS |
| Guaranteed visibility qualification | **FAIL** |
| Guaranteed absence of download-dependent selection | **FAIL** |
| Strict GO authorization validation | **FAIL** |
| Exact rational endpoint Holm-4 adjudication | PASS |
| Theorem 2 formulas | PASS |
| R2A attribution consistency | **FAIL** |

### P0-1 — Blind cohort qualification can admit invalid frames

`eval_objectron_blind.py:751–768, 807–830`

The parser initializes visibility to `1.0` and substitutes `1.0` when the visibility field is absent. It also accepts frames without an object annotation and does not match the annotation’s object ID to the selected object.

The local Objectron protobuf schema explicitly permits frames without annotations.

**Independent synthetic counterexample:** Nine frames with valid camera transforms and no object annotations were assigned visibility `1.0` and passed the angular selector with minimum separation approximately 15° and span 120°.

Furthermore, lines 792–801 and 850–906 replace failed downloads or decodes with later-ranked candidates. Ordered `executor.map` prevents completion-order selection bias, but timeout-dependent substitution still permits download-speed and file-size bias.

**Required before GO:** Reject missing or mismatched annotations, enforce explicit valid visibility, and distinguish geometric ineligibility from transport failures under a locked failure policy.

### P0-2 — Authorization and exclusion integrity are insufficiently enforced

`eval_objectron_blind.py:953–1014`

The two required SHA-256 comparisons are present, and the atomic lock is correctly placed. However:

- The GO predicate accepts an omitted `p0_blockers` field, `false`, or `{}`. I reproduced all three cases in memory.
- The evaluator does not require the correct `audit_id`.
- The DEV exclusion lists are read after lock acquisition without recomputing their ordered hashes against the frozen bundle.
- Cohort size, uniqueness and overlap checks rely on removable Python assertions.
- The evaluator does not verify the required Plan-A publication receipt.

A malformed authorization record can therefore satisfy the implemented predicate without satisfying preregistration §7.

**Required before GO:** Enforce the exact authorization schema, validate exclusion-list bindings before lock acquisition, use unconditional integrity failures, and independently establish the publication gate.

### P0-3 — R2A attribution departs from the locked R57 design

`CAPACITY_MATCH_DESIGN.md:36–41`, preregistration §5, evaluator lines 669–688.

The R57 design explicitly requires `DEV_MATCH_TARGET_UNMET` candidates to remain unmatched sensitivity arms. It requires successful DEV matching and blind accuracy difference within 2 pp, with its CI inside ±5 pp, for persisted matching.

R58 instead permits a controlled label with point differences within 3 pp and 0.15 nat despite failed DEV equivalence.

The new Tier B and Tier C predicates also overlap. Independent execution of the classification branch produced:

| ΔAcc3 | Δu3 | Implemented attribution |
|---:|---:|---|
| +4.0 pp | −0.16 nat | Tier B |
| −4.0 pp | +0.16 nat | Tier B |

Both cases exceed a positive Tier C threshold. Calling either unconditionally conservative is unjustified.

**Required before GO:** Preserve the unmatched-sensitivity attribution ceiling, or explicitly amend and independently review the changed design before unsealing. Make the tiers mutually exclusive and separate endpoint significance from mechanism attribution.

## 3. Independent numerical recomputation

### 3.1 Frozen rehearsal

**PASS.**

All 80 shared float64 arrays, each shaped `(100, 8)`, matched byte-for-byte between the freeze and rehearsal NPZ files.

| Metric | Result |
|---|---:|
| Compared scalar entries | 64,000 |
| Maximum absolute difference | **0.0** |
| Independent midpoint policy replay drift | **0.0** |
| Common-weight contrast checks | 96 / 96 |
| Common-weight maximum drift | **0.0** |
| Recorded rehearsal duration | 38.57 s |
| Recorded GPU minutes | 0.6428 |
| Recorded peak VRAM | 1.800 GiB |

The recorded rehearsal satisfies both resource thresholds.

### 3.2 Primary family O1–O4

I independently recomputed the paired differences, exact dyadic means, 100,000 sign-flip draws, 20,000 bootstrap draws, and rational Holm adjustments using seed `20261259`.

All contrast values are in mnat.

| Endpoint | Mean | Rehearsal 95% CI | Holm-4 p | + / − | MME | DEV adjudication |
|---|---:|---:|---:|---:|---:|---|
| O1 | 3.321714914 | [1.540841, 5.191005] | 78/100001 | 62 / 38 | 1.00 | CONFIRMED |
| O2 | 1.952018605 | [0.445297, 3.447829] | 650/100001 | 60 / 40 | 0.50 | CONFIRMED |
| O3 | 8.070401488 | [4.835592, 11.265993] | 8/100001 | 70 / 30 | 2.00 | CONFIRMED |
| O4 | 5.467610027 | [1.673857, 9.260400] | 618/100001 | 58 / 42 | 1.50 | CONFIRMED |

All four exactly reproduce the rehearsal adjudication. **These are DEV rehearsal results and establish no blind confirmation.**

The preregistration’s different confidence intervals also reproduce using the original exploration seed `20261258`.

| Endpoint | Independently reproduced original DEV CI |
|---|---:|
| O1 | [1.550257, 5.145724] |
| O2 | [0.469244, 3.468900] |
| O3 | [4.777256, 11.235638] |
| O4 | [1.676207, 9.297245] |

### 3.3 Zero-shot reversal family

| Endpoint | Mean mnat | Rehearsal 95% CI | Holm-4 p, less | + / − | Reversed |
|---|---:|---:|---:|---:|---|
| ZS1 | −3.459286242 | [−5.002186, −1.858421] | 9/100001 | 31 / 69 | true |
| ZS2 | −1.728434375 | [−2.888781, −0.542395] | 216/100001 | 36 / 64 | true |
| ZS3 | −14.206465641 | [−15.024428, −13.363977] | 4/100001 | 0 / 100 | true |
| ZS4 | −0.876581566 | [−1.406182, −0.414415] | 9/100001 | 44 / 56 | true |

All four reversal decisions reproduce.

### 3.4 R2A matching and curvature

| Metric | VGGT-L L2 | DINOv2-B L2 |
|---|---:|---:|
| Selected checkpoint | `ep16_lam2.0_dp0.10` | `ep18_lam2.0_dp0.10` |
| ΔAcc3, pp | −0.250000 | 0.000000 |
| ΔAcc3 95% CI | [−6.75, 6.00] | [−5.50, 5.50] |
| Δu3, nat | −0.098511517 | +0.017388129 |
| ΔAcc1, pp | +10.083333 | +6.000000 |
| MVOnly K | **−0.277995494** | +0.258160263 |
| AllView K | +2.333741745 | +1.650906192 |
| Width ratio | 6.099885× | 5.195057× |
| Δw_mid | −0.12143238 | −0.07038597 |
| Eligible candidates | 0 / 20 | 0 / 20 |

The deterministic checkpoint selection reproduces. Both L2 grids correctly record `DEV_MATCH_TARGET_UNMET`.

VGGT-L also exceeds the original 0.05-nat utility-match tolerance. DINOv2-B satisfies that separate point criterion.

### 3.5 R2B exact singleton parity and Theorem 2

All eight comparisons exhibit byte-identical singleton accuracy and utility arrays.

\[
\max|\Delta Acc_1|=0,\qquad \max|\Delta u_1|=0.
\]

Independent rational recomputation confirms

\[
w_{\rm mid}=\frac{a+2b+5c}{8a},\quad
\delta K=-2\delta b+\delta c,\quad
\delta W_{\rm signed}=\frac{\delta K}{8a},\quad
\delta w_{\rm mid}=\frac{2\delta b+5\delta c}{8a}.
\]

| Backbone | Regime | Arm vs FA | ΔK error | Δw_mid error |
|---|---|---|---:|---:|
| VGGT-L | L2 | QG | 0 | 1.459099e−17 |
| VGGT-L | L2 | Attn | 0 | 6.938894e−18 |
| VGGT-L | Natural | QG | 0 | 1.593777e−17 |
| VGGT-L | Natural | Attn | 0 | 4.878910e−19 |
| DINOv2-B | L2 | QG | 0 | 1.994932e−17 |
| DINOv2-B | L2 | Attn | 0 | 5.204170e−18 |
| DINOv2-B | Natural | QG | 0 | 8.565197e−18 |
| DINOv2-B | Natural | Attn | 0 | 1.387779e−17 |

Exact rational identity errors are zero. The displayed nonzero residuals arise from floating-point subtraction.

### 3.6 CPU protocol tests

I executed the seven test bodies with scratch storage and report writes redirected to memory. The resulting receipt matched the existing JSON byte-for-byte.

**7/7 reproduced.**

T7 independently yields `+9.161749823166963` and `−9.161749823166963` mnat, confirming exact sign inversion under frozen replay.

**P1 — T2 coverage is overstated.** It changes a digest string and fails at the outer bundle-file hash. It never exercises a corrupted decision bit through the bitmap decoder. My separate in-memory one-bit mutation reached the decoder and was correctly rejected.

## 4. Manuscript, statistical hygiene and publication

### Verified findings

- All **160 Table V numerical metric entries** reproduce at their displayed precision.
- The stated R58 primary means, original DEV confidence intervals, selected checkpoints, angular statistics and zero-shot reversal directions reproduce.
- Shared-object dependence and the prohibition on pooling into 200 independent observations are explicit.
- The single-camera handheld walk-around limitation is explicit.
- The manuscript contains three theorem environments, six tables, 24 bibliography entries and 24 distinct cited keys. No missing citation keys or unresolved source labels were found.
- The existing build log records 15 pages, with one 3.68155-point overfull equation box.

### P1 — Claim-impacting corrections

| Finding | Evidence and required correction |
|---|---|
| Incorrect singleton parameter counts | Preregistration line 39 states 525,825 / 394,497. Checkpoint tensor storage and architecture give **526,081 / 394,753**. |
| Negative curvature overinterpretation | Negative \(K\) establishes reversed root ordering. It does not establish supermodularity. VGGT-L MVOnly has \(u(3)=3.259583 < u(1)+u(2)=4.093051\), directly contradicting supermodularity. |
| Equivalence language | The reported CI widths are observed paired-bootstrap widths. Calling them irreducible binomial bounds overstates what the experiment establishes. |
| Seed provenance | The archived R54 manifest and R51 code use two base seeds. R58 uses four. Section VII’s claim of the same four seeds as the earlier confirmation needs correction. |
| Missing diagnostic outputs | The evaluator computes Oracle utility internally but omits it from saved policy arrays and the summary. Signed-width prediction is recorded without an observed-error comparison. |
| Backbone binding | R58 verifies the 32 heads but does not bind the externally supplied backbone checkpoints or implementation to the audited manifest. |
| Dataset ledger | `DATASETS.csv` marks blind ID intersection as checked before the test cohort exists. Record it as pending until actual selection. |
| Premature certification | `STATUS.md` and the reproduction guide contain completed-GO wording while certification and publication remain pending. |

### Publication hygiene

All 20 currently identifiable R58 publication-candidate `.tex`, `.md`, `.json` and `.csv` files passed the requested private-marker scan. This includes an empty audit-report placeholder.

**P1:** The publication-bound DEV training Python script contains a private cache identifier at line 9. Sanitize it before Plan-A publication.

The local research HEAD remains `58abe98202a6f79aa325c9e662bc2b6e29c898b2`, and the local Plan-A publication reference remains the R57 SHA `57127ba421f427fb427c1bfe36e00146e178f654`. R58 publication is pending. No remote verification was attempted under the network prohibition.

### GPU ledger

The reported arithmetic is correct.

\[
1.4833+3.4273+3.0000+1.0333=8.9439
\]

\[
17.5874+8.9439=26.5313,\qquad
60.0000-26.5313=\boxed{33.4687}.
\]

Remaining capacity is **55.7812%**.

The original exploration receipt verifies 3.4273 GPU-min, and the rehearsal summary verifies 0.6428 GPU-min. The 1.0333 rehearsal charge and other aggregate retry charges lack individually reconciled receipts in the inspected R58 artifacts. The preregistration’s approximate remaining balance of 36 GPU-min should also be reconciled.

### P2 — Minor corrections

- Section VII’s ZS3 mean rounds to **−14.206**, not −14.207 mnat.
- The maximum floating midpoint residual is `1.9949319973733282e-17`. Use `≤2.00e-17` as a valid upper bound.
- The evaluator docstring still mentions 18 weights instead of 32.
- Table I displays 13 finite horizons from the underlying 20-horizon enumeration.
- `STATUS.md` retains an obsolete R53 pause instruction in its final section.

I checked historical numerical references against available aggregate artifacts and archived reviews. Some historical analytical rounds have no raw JSON/NPZ outputs, so exhaustive raw-artifact certification of every historical `STATUS.md` number is unavailable. No historical sealed data was reopened.

## Final disposition

**Three P0 blockers prevent certification.** Preserve the verified freeze artifacts and all DEV numerical results. Correct the qualification logic, authorization gate and attribution rules before seeking renewed independent certification. Any amended preregistration requires updated SHA-256 bindings and renewed verification.

**R59 remains sealed. No blind attempt has been consumed.**

```json
{
  "audit_id": "R58-AUDIT-GO",
  "binding_verdict": "NO-GO",
  "preregistration_sha256": "f1afe5a30b150a0f6f829439f0eb2947224e541a5fef24a1d2e6d63ec1a19858",
  "manifest_sha256": "25e36bf0282caa0f8226d8a8f8bb185b1bbf589dee8b0f5038d778fb68f2c38d",
  "bundle_file_sha256": "8a49062dae1f91d958d59258dfdcb9ab6b9f3d497e8daa8271bf10d7a28f9b3b",
  "rehearsal_max_abs_diff": 0.0,
  "blind_test_physically_absent": true,
  "p0_blockers": [
    "P0-1: Blind qualification accepts missing visibility or object annotations and does not bind annotation object IDs. Timeout-dependent candidate replacement also invalidates the unconditional download-bias guarantee.",
    "P0-2: GO enforcement accepts missing or malformed p0_blockers, omits audit identity validation, and consumes unverified DEV exclusion lists after lock acquisition. Mandatory integrity checks rely on removable assertions.",
    "P0-3: R2A controlled attribution contradicts the R57-M2 unmatched-sensitivity rule following DEV_MATCH_TARGET_UNMET. Tier B and Tier C overlap and can misclassify conflicting recognition differences."
  ],
  "p1_findings": [
    "T2 reaches the outer bundle digest check rather than testing a mutated bitmap bit. Independent direct bitmap mutation was correctly rejected.",
    "Correct singleton encoder parameter counts to 526081 and 394753.",
    "Negative K does not establish supermodularity. The observed VGGT-L MVOnly utility violates a supermodularity inequality.",
    "Describe the observed equivalence intervals as paired bootstrap intervals and retain the failed DEV equivalence status.",
    "Correct historical two-seed versus R58 four-seed provenance.",
    "Persist Oracle diagnostics and observed signed-width verification.",
    "Bind the supplied backbone checkpoints and implementation to the audited execution.",
    "Mark blind ID intersection verification as pending and remove premature GO claims.",
    "Sanitize the private cache identifier in the DEV training script before publication.",
    "Reconcile individual GPU retry and rehearsal charges with supporting receipts. The cumulative ledger arithmetic is correct.",
    "R58 Plan-A publication and remote SHA verification remain pending."
  ],
  "p2_notes": [
    "Section VII ZS3 rounds to -14.206 mnat.",
    "Use 2.00e-17 as the upper bound for the observed midpoint residual.",
    "Correct stale evaluator docstring references to 18 weights.",
    "Table I displays 13 finite horizons from the 20-horizon enumeration.",
    "Remove or relabel the obsolete R53 pause instruction in STATUS.md.",
    "The existing LaTeX log contains one 3.68155-point overfull equation box.",
    "Some historical STATUS claims have archived review evidence without corresponding raw JSON or NPZ artifacts."
  ]
}
```