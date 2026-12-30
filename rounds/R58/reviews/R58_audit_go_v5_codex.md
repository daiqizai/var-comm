# R58-AUDIT-GO-v5 — **NO-GO**

**One P0 custody blocker.** The current on-disk evidence passes independent verification. The amended executable fails to enforce that evidence against subsequent alteration.

### Independent verification

| Audit item | Result |
|---|---|
| All four requested diffs against HEAD | Reviewed |
| Preregistration, manifest and bundle SHA-256 | **PASS — all exact** |
| 32 heads, 5 backbone artifacts, 120 betas, 360 policies | PASS |
| DEV rehearsal, 80 reference arrays | PASS — maximum drift `0.0` |
| Attempt 1 and 2 locks and abort records | Consistent with historical evidence |
| Attempt 3 lock | Absent |
| Blind metrics, utilities, run receipt and manifest | Absent |
| Cached bike objects | PASS — 10 directories, 90 fully decoded JPEGs |
| CPU protocol suite | **10/10 PASS** — independently reproduced in memory |

Recomputed JPEG manifest SHA-256 matches exactly:

`e8cfc0e2141bc63adbb8d75956d607efa211fdb65166a7d556af0cff33760f52`

### P0 — Custody gate accepts contradictory evidence

In `eval_objectron_blind.py:1485–1508`, the evaluator checks prior records by existence and compares cached JPEGs against a mutable local receipt. It never validates the exposure counters or independently enforces the preregistered JPEG digest.

Independent, memory-only counterexamples established that the custody gate accepts:

- A receipt declaring previous inference and evaluation metrics.
- An empty cache accompanied by a matching zero-directory receipt.
- Swapped JPEG byte contents accompanied by an updated receipt digest.

The publication validator at lines 361–365 excludes both abort receipts. T6 repeats the same incomplete checks.

**Required correction:** Bind both preserved receipts and locks to independently verified digests, enforce zero exposure counters and the exact preregistered 10-directory/90-JPEG manifest, and add rejection tests for these counterexamples.

### Other findings

- **Ordering and substitution — PASS.** Stage-1 selection is unchanged. Six-worker ordered `ex.map` preserves cohort order. Simulated persistent short downloads aborted after 20 cycles without substitution.
- **JPEG reuse — PASS on current evidence.** Exact filenames and full decoding are enforced. Invalid reuse falls back to the same sequence URL.
- **P1 transport integrity.** Lines 1345–1350 accept matching byte length even when curl returns an error. An independent simulation reproduced this behavior.
- **P1 GPU accounting.** Deferred initialization preserves TF32-off and the 0.25 memory cap. Both historical executables initialized CUDA before streaming, so their claimed zero GPU-minute charges require reconciliation despite zero inference.

No files were modified, no network requests were made, and no GPU inference was executed.

```json
{
  "audit_id": "R58-AUDIT-GO-v5",
  "binding_verdict": "NO-GO",
  "preregistration_sha256": "f41daff65fec43ef0f810532be5ba92cfb3caad59bbac75252578b4f6cac1af6",
  "manifest_sha256": "035d3457373b319224df13549585b871f25609ecfabeaa29e6f502647e7a3bdb",
  "bundle_file_sha256": "121e828062eb3bded9c2df4449a6f3e949ae03821f94f8138b7937abdcfa0402",
  "rehearsal_max_abs_diff": 0.0,
  "blind_eval_zero_inference_verified": true,
  "blind_metrics_absent": true,
  "stage2_partial_jpegs_count": 10,
  "p0_blockers": [
    "The pre-lock custody gate accepts contradictory exposure counters and modified JPEG contents paired with a modified local receipt. Independently bind prior records and enforce the preregistered JPEG digest and exact counts before acquiring Attempt 3."
  ],
  "p1_findings": [
    "Stage-2 accepts exact-length downloads despite nonzero curl exit status and lacks immutable remote entity validation.",
    "Historical Attempts 1 and 2 initialized CUDA before streaming. Their zero GPU-minute charges require reconciliation. The amended evaluator also lacks failure-path CUDA billing."
  ],
  "p2_notes": [
    "All requested artifact hashes and the independently recomputed 90-JPEG manifest match exactly.",
    "The CPU suite independently reproduced all 10 recorded PASS results using in-memory fixtures.",
    "Stage-1 selection logic is unchanged. Attempt 2 did not persist its complete selected-frame manifest, limiting independent cross-attempt identity verification.",
    "Corrected custody enforcement, independent reaudit and verified Plan-A publication remain required before Attempt 3."
  ]
}
```