# R58-AUDIT-GO-v6 — NO-GO

**The v5 custody blocker is closed. One GPU-budget authorization blocker remains, and failure-path billing is incomplete.**

### Independent verification

| Audit item | Result |
|---|---|
| All seven requested SHA-256 digests | **PASS — exact matches** |
| 32 heads, 5 backbone artifacts, 120 betas, 360 policies | PASS |
| DEV rehearsal, 80 reference arrays | PASS — maximum drift `0.0` |
| Both historical locks and abort receipts | PASS |
| All three v5 custody counterexamples | **REJECTED**, including optimized Python execution |
| Publication gate binding both abort receipts | PASS |
| Attempt 3 lock and blind evaluation outputs | Absent |
| Historical blind inference | Zero verified |
| CPU protocol suite | **10/10 PASS**, independently reproduced in memory |

Independently decoded all 90 JPEGs across 10 directories. The recomputed manifest SHA-256 matches exactly.

`e8cfc0e2141bc63adbb8d75956d607efa211fdb65166a7d556af0cff33760f52`

### Remediation findings

**P0 custody — CLOSED.** `eval_objectron_blind.py:1204–1291` independently enforces pinned digests, exposure counters, counts and live cache integrity. Lines 372–383 bind both abort receipts. Independent tests rejected missing and modified receipt blobs individually.

**P1 transport — CLOSED for the requested conditions.** Lines 1326–1349 and 1428–1467 enforce HEAD metadata, resumed `If-Match`, successful curl exit and exact byte length. Simulated persistent nonzero exits with matching lengths aborted after 20 cycles.

**P0 GPU authorization — UNRESOLVED.** The reconciliation transparently discloses the historical idle-context durations. However, `<private_auth_record>:14` explicitly requires all failures and retries to be charged in full.

| Accounting basis | GPU-min |
|---|---:|
| Recorded pre-R59 charges | 27.7921 |
| Three disclosed idle-context aborts | 34.8334 |
| Full-charge cumulative total | **62.6255** |
| Authorized cap | 60.0000 |
| Excess | **2.6255** |

I found no documented authorization exempting these failures. The historical control flow supports zero blind inference, although independent kernel telemetry was unavailable. The accounting basis requires resolution before Attempt 3.

**P1 failure billing — PARTIAL.** Lines 1636–1652 correctly bill ordinary initialization and evaluation exceptions. Independent in-memory fault injection confirmed that `KeyboardInterrupt` and `SystemExit` escape without a billing receipt. The ledger describes `try/finally`, while the implementation uses `except Exception`.

The current Plan-A publication remains v1.3. Verified v1.5 publication is still required separately before execution.

No files were modified, network requests issued, or GPU operations executed during this audit.

```json
{
  "audit_id": "R58-AUDIT-GO-v6",
  "binding_verdict": "NO-GO",
  "preregistration_sha256": "44c83f42367b3542dcd32260f8425a4febb508aaa7cf1e7faf480125127289d4",
  "manifest_sha256": "0139f35182f389d54e82954ce5d85bc7631d6ea166fc2764bcd22503627be418",
  "bundle_file_sha256": "121e828062eb3bded9c2df4449a6f3e949ae03821f94f8138b7937abdcfa0402",
  "rehearsal_max_abs_diff": 0.0,
  "blind_eval_zero_inference_verified": true,
  "blind_metrics_absent": true,
  "stage2_partial_jpegs_count": 10,
  "p0_blockers": [
    "<private_auth_record>:14 requires full charging of failures and retries. Including the three disclosed CUDA-context aborts gives 62.6255 GPU-min against the 60.0000 cap. Resolve the authorization basis before Attempt 3."
  ],
  "p1_findings": [
    "CUDA failure billing catches Exception only. Independently injected KeyboardInterrupt and SystemExit produced no billing receipt. The ledger incorrectly describes try/finally coverage."
  ],
  "p2_notes": [
    "All seven requested hashes match. The independently decoded 10-directory, 90-JPEG cache matches the pinned manifest exactly.",
    "All three v5 custody counterexamples were rejected. Both abort receipts are enforced by the publication validator.",
    "The CPU protocol suite independently reproduced all 10 PASS results in memory.",
    "Stage-2 passed the requested HEAD metadata, resumed If-Match, curl exit-status and exact-length checks. The initial GET does not carry If-Match.",
    "Zero blind inference is supported by historical executable control flow and preserved evidence. Independent historical GPU kernel telemetry was unavailable.",
    "The current Plan-A publication remains v1.3. Verified amended publication remains mandatory before Attempt 3."
  ]
}
```