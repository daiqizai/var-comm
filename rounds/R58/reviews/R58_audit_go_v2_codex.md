# R58-AUDIT-GO-v2 — Independent pre-unseal audit

## Binding verdict — **NO-GO**

**Keep `OBJECTRON-BLIND-EVAL` sealed.** The frozen numerical artifacts reproduce exactly. However, the publication gate still accepts invalid publication evidence, and two signed-width residuals exceed the requested acceptance bound.

This audit was strictly read-only. No files were modified, network data downloaded, GPU evaluations launched, or sealed holdouts accessed.

## 1. Holdout custody — PASS

| Verification | Independent result |
|---|---:|
| R59 blind-test cache | `ENOENT` |
| Attempt-1 exclusive lock | `ENOENT` |
| Designated test bytes | 0 |
| Official DEV-train / DEV-calib | 100 / 100 |
| Sequence overlap | 0 |
| Verified exclusions including R57 | 204 |
| Verified unique DEV JPEG hashes | 1,944 / 1,944 |

Both designated paths returned `ENOENT` at initial and final inspection. No blind attempt was consumed.

## 2. P0 closure verification

| Finding | Verdict | Independent evidence |
|---|---|---|
| P0-1 — Qualification and transport | **PASS on targeted cases** | All four parser counterexamples behaved correctly. Simulated persistent index, annotation, video download and ffmpeg failures raised `TRANSPORT_ABORT` without substitution. |
| P0-2 — Authorization and publication | **FAIL** | All five specified malformed GO variants were rejected before locking. Publication evidence remains insufficiently bound. |
| P0-3 — Attribution and partition | **PASS** | Both arms retain `DEV_MATCH_TARGET_UNMET` and `UNMATCHED_SENSITIVITY_ARM`. Endpoint significance is separated from mechanism attribution. |

### P0-1 — Synthetic parser results

| Nine-frame sequence | Result |
|---|---|
| Missing `ObjectAnnotation` | REJECTED |
| Matching annotation, omitted visibility | REJECTED |
| Mismatched ID, visibility 1.0 | REJECTED |
| Matching ID, visibility 0.85 | ACCEPTED |

The valid sequence produced 15° minimum separation and 120° span.

An additional counterexample exposed a remaining robustness issue. Nine geometrically valid frames with omitted frame IDs qualified with nine identical IDs of zero. This should be rejected before video extraction.

### P0-2 — Blocking publication-gate counterexample

The actual pre-lock verification block at `eval_objectron_blind.py:1269–1282` accepted both synthetic receipts below when their other required fields matched.

| Supplied `published_sha` | Pre-lock result |
|---|---|
| `0000000000000000000000000000000000000000` | ACCEPTED |
| `57127ba421f427fb427c1bfe36e00146e178f654` — historical R57 publication | ACCEPTED |

`validate_publish_receipt` at lines 311–324 checks SHA syntax, the declared verification status, branch and artifact hashes. It never establishes that the supplied commit is the audited R58 publication snapshot required by preregistration §7.

Other results:

- All five requested malformed GO variants raised `TamperVerificationError`.
- Reordered DEV split lists were rejected.
- GO validation, receipt validation and exclusion verification precede exclusive locking.
- The evaluator contains zero AST `assert` statements.
- The GO validator still accepts missing or malformed `p1_findings` and `p2_notes`.
- The imported image loader retains a removable frame-hash assertion at `run_r58_objectron_dev_explore_and_freeze.py:169`.

**Required closure:** Bind the receipt to independently established R58 publication evidence, enforce the complete authorization schema, and make the imported frame-integrity check unconditional.

### P0-3 — Diagnostic partition

All 121 independently constructed boundary and conflicting-sign cases matched the preregistered partition, with zero overlaps or gaps.

| ΔAcc3 | Δu3 | Classification |
|---:|---:|---|
| +4.0 pp | −0.16 nat | `DIAG_MIXED_OR_ALLVIEW_HIGHER` |
| −4.0 pp | +0.16 nat | `DIAG_MIXED_OR_ALLVIEW_HIGHER` |

Both L2 grids independently reproduced zero eligible checkpoints out of 20 and the registered deterministic selections.

## 3. Cryptographic and numerical verification

| Verification | Result |
|---|---:|
| Preregistration, manifest and bundle bindings | PASS |
| Head checkpoints | 32/32 |
| External backbone artifacts | 5/5 |
| Receiver configurations | 40/40 |
| Betas | 120/120 |
| Boundary-hit temperatures | 0 |
| Independently recomputed policy entries | 360/360 |
| Shared float64 rehearsal arrays | 80/80 |
| Compared scalar entries | 64,000 |
| Maximum rehearsal drift | **0.0** |
| Oracle contrasts reproduced | 40/40 |
| Common-weight contrasts reproduced | 96/96 |
| CPU protocol tests | **10/10 PASS** |
| Table V numerical entries | 160/160 |

The original v1 canonical payload hash also reproduces after excluding the newly introduced backbone binding. The existing frozen numerical content was preserved.

All ten test bodies executed with scratch storage and report writes redirected to memory. The resulting receipt matched the saved JSON byte-for-byte. T2 reached `_decode_bits` and rejected the actual mutated decision bit.

### Signed-width acceptance — FAIL

Independent recomputation from the rehearsal NPZ confirms the persisted residuals.

| VGGT-L L2 comparison | `delta_W_signed_err` | Requested bound |
|---|---:|---|
| QG versus FA | 2.3418766925686896e−17 | FAIL |
| Attn versus FA | 2.2551405187698492e−17 | FAIL |

The other six cells pass. Maximum midpoint residual is `1.9949319973733282e-17`, satisfying its bound. All eight exact rational identities hold, and singleton parity is exact.

The signed-width discrepancy arises from floating-point subtraction. Nevertheless, the explicit `≤ 2.00e-17` claim in `R58_summary_zh.md:26,34` is false.

### Independent DEV endpoint replay

| Endpoint | Mean mnat | Exact adjusted p |
|---|---:|---:|
| O1 | +3.321715 | 78/100001 |
| O2 | +1.952019 | 650/100001 |
| O3 | +8.070401 | 8/100001 |
| O4 | +5.467610 | 618/100001 |
| ZS1 | −3.459286 | 9/100001 |
| ZS2 | −1.728434 | 216/100001 |
| ZS3 | −14.206466 | 4/100001 |
| ZS4 | −0.876582 | 9/100001 |

All eight rehearsal decisions reproduce using independent integer sign-flip and bootstrap calculations. These remain DEV results.

## 4. All eleven P1 findings

| ID | Finding | Closure |
|---|---|---|
| P1-1 | Direct bitmap-bit mutation | PASS |
| P1-2 | Singleton counts 526,081 / 394,753 | PASS |
| P1-3 | Negative K interpretation | PASS |
| P1-4 | Observed paired-bootstrap CI wording | PASS |
| P1-5 | Four versus two base seeds | PASS |
| P1-6 | Persisted Oracle and signed-width verification | **PARTIAL — two residuals exceed bound** |
| P1-7 | Five backbone artifact bindings | PASS |
| P1-8 | Pending blind intersection and premature GO wording | PASS |
| P1-9 | Private-marker sanitization | PASS |
| P1-10 | GPU ledger reconciliation | **PARTIAL — supporting evidence** |
| P1-11 | Plan-A publication and remote verification | **PENDING** |

The private-marker scan found zero requested markers across 32 identified publication candidates, excluding private prompts and build logs.

The GPU arithmetic reconciles exactly:

\[
1.4833+3.4273+3.0000+1.0333+1.2608=10.2047
\]

\[
17.5874+10.2047=27.7921,\quad
60-27.7921=\boxed{32.2079}.
\]

Remaining capacity is **53.6798%**. The v1 rehearsal receipt references the subsequently replaced v2 summary. Individual failed-run and full-process timing evidence remains incomplete.

The local publication reference remains the R57 SHA. Remote verification was deliberately excluded under the network prohibition.

## 5. All seven P2 notes

| ID | Finding | Closure |
|---|---|---|
| P2-1 | ZS3 rounded to −14.206 | PASS |
| P2-2 | Midpoint residual ≤ 2.00e−17 | PASS |
| P2-3 | Evaluator docstring states 32 weights | PASS |
| P2-4 | Table I caption states 13 representative finite horizons from 20 | PASS |
| P2-5 | Obsolete R53 pause instruction removed | PASS |
| P2-6 | Existing LaTeX log overfull hboxes | PASS — 0 |
| P2-7 | Historical raw-artifact availability | **Existing limitation remains** |

Additional editorial inconsistencies remain. Section VII line 64 states 40 temperatures where the bundle contains 120, and `STATUS.md:16` still mentions seven protocol tests.

## Final disposition

**P0-2 remains blocking.** A subsequent Plan-A push alone does not repair the demonstrated authorization weakness.

Correct the publication binding, signed-width acceptance discrepancy and remaining integrity issues before renewed independent certification. Preserve the verified frozen numerical artifacts and keep R59 sealed.

```json
{
  "audit_id": "R58-AUDIT-GO-v2",
  "binding_verdict": "NO-GO",
  "preregistration_sha256": "1a0cebb0ecd410ec7f37b6994d5660f2dc70675032b6c046ebeb415aafec664f",
  "manifest_sha256": "149073dd6a5fb3c8ade6bda3382dddd7c54b79e2a7642440adeb394dbdebc245",
  "bundle_file_sha256": "121e828062eb3bded9c2df4449a6f3e949ae03821f94f8138b7937abdcfa0402",
  "rehearsal_max_abs_diff": 0.0,
  "blind_test_physically_absent": true,
  "p0_blockers": [
    "P0-2: The actual pre-lock publication gate accepts both an all-zero published_sha and the historical R57 publication SHA with otherwise matching receipt fields. It does not establish the audited R58 clean snapshot identity required by preregistration section 7. Complete GO schema enforcement also remains incomplete."
  ],
  "p1_findings": [
    "P1-6: Persisted VGGT-L L2 signed-width residuals are 2.3418766925686896e-17 and 2.2551405187698492e-17, exceeding the requested 2.00e-17 bound. Exact rational identities hold.",
    "P1-10: GPU ledger arithmetic reconciles, but the v1 rehearsal source now references the v2 summary and independent retry/full-process timing receipts remain incomplete.",
    "P1-11: R58 Plan-A publication and remote SHA verification remain pending.",
    "Additional integrity finding: Nine synthetic valid poses with omitted frame IDs qualify with nine identical frame IDs. Require distinct selected frame IDs.",
    "Additional integrity finding: The imported load_cohort_arrays function still relies on a removable assert for frame SHA-256 verification."
  ],
  "p2_notes": [
    "P2-7: Some historical STATUS claims remain supported by archived reviews without corresponding raw JSON or NPZ artifacts.",
    "Section VII line 64 reports 40 interior temperatures. The verified bundle contains 120 beta entries across 40 receiver configurations.",
    "STATUS.md line 16 retains a stale reference to seven protocol tests. All ten current tests reproduced.",
    "The R58 Chinese summary retains stale Table I and audit-identifier wording."
  ]
}
```