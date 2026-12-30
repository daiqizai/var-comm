# R58-AUDIT-GO-v3 — Independent pre-unseal audit

## Binding verdict — **GO**

**P0-2 is closed.** All targeted blocking counterexamples were rejected, the frozen numerical artifacts reproduce exactly, and the complete CPU protocol suite passed independently.

I certify the audited R58 snapshot for **one R59 `OBJECTRON-BLIND-EVAL` attempt, following successful Plan-A publication and remote SHA verification**.

The audit was strictly read-only and offline. No files were modified, no GPU evaluations were launched, and no sealed holdout was accessed.

## 1. Physical absence and custody — PASS

| Verification | Independent result |
|---|---:|
| R59 blind-test cache | `ENOENT` |
| Attempt-1 exclusive lock | `ENOENT` |
| Designated test bytes | **0** |
| DEV-train / DEV-calib | 100 / 100 |
| Sequence overlap | 0 |
| Verified exclusions including R57 | 204 |
| Unique DEV JPEG hashes verified | 1,944/1,944 |

Both designated paths returned `ENOENT` at initial and final inspection. No blind attempt was consumed.

## 2. P0-2 complete closure — PASS

### Git-bound publication gate

Independent calls to `validate_publish_receipt` with `check_git_tree=True, check_remote=False` produced the required results.

| Supplied publication SHA | Result |
|---|---|
| `0000000000000000000000000000000000000000` | `TamperVerificationError` |
| `57127ba421f427fb427c1bfe36e00146e178f654` | `TamperVerificationError` |

The historical R57 commit was rejected because its tree lacks the required R58 preregistration.

Inspection of `eval_objectron_blind.py:313–365` confirms verification of the publication reference, commit type, all three required blob SHA-256 digests and remote branch identity.

The live execution order is correct.

| Source lines | Operation |
|---|---|
| 1286–1290 | Frozen bundle, weights and backbone verification |
| 1323 | Complete GO authorization validation |
| 1324 | Publication validation with both checks enabled by default |
| 1325 | Cryptographic DEV exclusion verification |
| 1332 | Exclusive `O_CREAT \| O_EXCL` lock |
| 1348 | First blind-cohort streaming call |

Additional in-memory Git simulations rejected each individual blob mismatch, incorrect publication reference, invalid commit type, remote mismatch and empty remote response.

The local publication reference remains the R57 SHA. Actual remote verification is intentionally deferred to Plan-A synchronization and does not block this verdict.

### Complete GO schema

**41/41 independently constructed malformed records raised `TamperVerificationError`.**

These included all requested missing and non-list fields, the obsolete v2 audit identifier, Boolean `False` as rehearsal drift, nonempty blockers, incorrect hashes and invalid physical-absence declarations.

A complete valid v3 record passed.

### Imported frame integrity

`run_r58_objectron_dev_explore_and_freeze.py:169–170` now performs an unconditional SHA-256 comparison and raises `RuntimeError`.

An intentionally incorrect DEV frame digest was rejected under both ordinary execution and optimized compilation. The frame loader and evaluator contain zero removable AST assertions.

## 3. Remaining closure and regression checks

| Finding | Result | Independent evidence |
|---|---|---|
| Distinct frame IDs | PASS | Omitted, repeated zero, mixed omitted/zero and single-duplicate cases rejected |
| P0-1 qualification | PASS | Missing annotation, visibility and matching object identity rejected |
| P0-1 transport | PASS | Simulated persistent index, annotation, video and decode failures raised `TRANSPORT_ABORT` |
| P0-3 attribution | PASS | Both L2 grids reproduce 0/20 eligible checkpoints and retain `UNMATCHED_SENSITIVITY_ARM` |
| Diagnostic partition | PASS | 121/121 boundary and conflicting-sign cases |
| P1-6 signed width | PASS | All eight exact rational identities hold |
| P1-10 ledger correction | PASS | v1 source is `null` and explicitly superseded |
| Section VII temperatures | PASS | 120 temperatures across 40 configurations |
| `STATUS.md:16` | PASS | `10 项协议测试` |
| Chinese summary | PASS | Correct horizon description, v3 identifier and residual bounds |
| Table V | PASS | 160/160 numerical entries |
| LaTeX overfull hboxes | PASS | 0 |
| Undefined references/citations | PASS | 0 |

### Exact residual verification

| Quantity | Recomputed maximum | Required bound |
|---|---:|---:|
| Rational identity error | **0.0** | 0.0 |
| `delta_K_err` | 0.0 | 0.0 |
| `delta_W_signed_err` | 2.3418766925686896e−17 | 2.40e−17 |
| `delta_wmid_err` | 1.9949319973733282e−17 | 2.00e−17 |
| Singleton accuracy drift | 0.0 | 0.0 |
| Singleton utility drift | 0.0 | 1e−12 |

The corrected Chinese summary accurately reports both floating-point maxima.

### GPU ledger

The six recorded entries reconcile exactly.

\[
1.4833+3.4273+3.0000+1.0333+1.2608+0
=10.2047
\]

\[
17.5874+10.2047=27.7921
\]

\[
60.0000-27.7921=\boxed{32.2079\text{ GPU-min}}
\]

Remaining capacity is **53.6798%**. The superseded v1 rehearsal no longer references the v2 summary. Independent raw timing evidence for every historical failed attempt and full-process charge remains incomplete.

## 4. Cryptographic and numerical verification — PASS

| Verification | Independent result |
|---|---:|
| Preregistration, manifest and bundle bindings | PASS |
| Head checkpoints | 32/32 |
| External backbone artifacts | 5/5 |
| Receiver configurations | 40/40 |
| Temperature entries | 120/120 |
| Boundary hits | 0 |
| Independently reconstructed policy entries | 360/360 |
| Component bitmap digests and exact rate pairs | 1,080/1,080 |
| Shared float64 rehearsal arrays | 80/80 |
| Compared scalar entries | 64,000 |
| Maximum rehearsal drift | **0.0** |
| Persisted midpoint policy arrays | 200/200 |
| Common-weight contrasts | 96/96 |
| CPU protocol suite | **10/10 PASS** |

All shared rehearsal arrays are byte-identical. The 120 temperature entries comprise 108 interior fitted entries and 12 shared fixed singleton entries, all strictly inside the temperature bounds.

Additional verified hashes:

| Artifact | SHA-256 |
|---|---|
| Evaluator | `885e168e33a4f4ce85ca4fa0aa13baef9439b63e602f1f6a283af556b7f5d132` |
| Canonical bundle payload | `81be435143fe89c13b8cf6b0dbaf9e7e0467c8e332eb97a86a52aa1cc6935bca` |
| Frozen DEV NPZ | `b1b84769d0a6e280b48122cf4a5107b1324fb8e2557d79a62c5da726c391d4e6` |
| Rehearsal NPZ | `cd7fccaae1e733eba873dbaf7bc45f019da17c012f2ef83638d7ecfd9aab878f` |

### Independent endpoint replay

Exact integer sign-flip and bootstrap recomputation reproduced all eight DEV decisions.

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

These remain development results.

### Protocol suite

All ten original test bodies executed with scratch copies and report writes redirected to memory. The resulting receipt matched the persisted JSON byte-for-byte. T2 reached `_decode_bits` and rejected the actual mutated decision bit.

## 5. Nonblocking residual observations

- `STATUS.md:10` retains an insufficiently qualified `err <= 2.00e-17` statement. The signed-width maximum requires the separately documented `2.40e-17` bound.
- The preregistration heading and `STATUS.md:9` retain v1.1 labels. The operative protocol field specifies v1.2. The evaluator docstring at line 25 retains v2, while executable authorization correctly requires v3.
- The existing 15-page build log meets the requested overfull-box and citation criteria. It also contains 132 font warnings and 13 `hyperref` warnings.
- Historical raw-artifact availability remains limited for some earlier analytical rounds, consistent with P2-7.

None changes the frozen numerical payload, registered adjudication, holdout custody or mandatory publication gate.

## Final disposition

**GO — zero remaining P0 blockers.**

The authorization applies to the exact hashes below. Plan-A publication and successful live remote verification remain mandatory before exclusive lock acquisition and the single R59 unsealing.

```json
{
  "audit_id": "R58-AUDIT-GO-v3",
  "binding_verdict": "GO",
  "preregistration_sha256": "200391fd15296e3b655ce2591664ec0d26d2c85fcd547952103fa47e9cfc19b1",
  "manifest_sha256": "1f3ac53b9caf0c7725816cf6a99bea4b73182966d916f65227c66272615ce101",
  "bundle_file_sha256": "121e828062eb3bded9c2df4449a6f3e949ae03821f94f8138b7937abdcfa0402",
  "rehearsal_max_abs_diff": 0.0,
  "blind_test_physically_absent": true,
  "p0_blockers": [],
  "p1_findings": [
    "P1-10 nonblocking evidence limitation: the v1 rehearsal is correctly marked superseded with source_artifact null and billing reconciles exactly, but independent raw timing receipts remain incomplete for historical retry and full-process charges."
  ],
  "p2_notes": [
    "STATUS.md line 10 retains an unqualified 2.00e-17 residual bound. The verified signed-width bound is 2.40e-17 and the midpoint bound is 2.00e-17.",
    "The preregistration heading and STATUS.md line 9 retain v1.1 labels, and the evaluator docstring retains v2. The operative protocol is v1.2 and executable authorization requires R58-AUDIT-GO-v3.",
    "The existing 15-page build has zero overfull hboxes and zero undefined references or citations, with 132 font warnings and 13 hyperref warnings.",
    "P2-7: Some historical analytical rounds retain archived review evidence without corresponding raw JSON or NPZ artifacts."
  ]
}
```