# R28-REV — Binding S2/S3 Amendment

**Verdict: APPROVED PRE-EXECUTION CORRECTION.** The original eligibility intersection is mathematically empty. This amendment supersedes the conflicting S2/S3 eligibility clauses in Section 5.

**Reference verified.** The R26 factorial CSV matches its recorded SHA-256. Both the CSV and `pilot_summary.json` confirm the five-seed COIL reference values and frozen \(w=0.23\) pass counts.

### S2 — ALOI-CALIB operating-point lock

1. Retain COIL M1 as the sole reference, preserving the original mechanism-transfer hypothesis.
2. Freeze \(a_{\rm ref}=6007/36000=0.166861111\ldots\).
3. For each \(\ell\in\{L2,L3,M1\}\), compute \(a_\ell\) using the registered `feature_avg`, `subset_beta`, \(60^\circ\) singleton Acc1 averaged across seeds 2401–2405.
4. **Replace the original eligibility inequalities** with
   \[
   |a_\ell-a_{\rm ref}|\le0.075
   \iff a_\ell\in[3307/36000,\;8707/36000].
   \]
5. Select the eligible level minimizing \(|a_\ell-a_{\rm ref}|\). Resolve exact ties in priority order **M1 → L3 → L2**. Use unrounded values.
6. Selection uses exclusively single-view Acc1. No fusion gains, \(\kappa_3\), decomposition, shuffle or codec results may inform selection.
7. If no level qualifies, **STOP `OPERATING_POINT_UNRESOLVED`**. CONFIRM remains sealed. Otherwise freeze the primary before CONFIRM access.

### S3 — ALOI-CONFIRM eligibility

8. Require the locked primary's identically computed CONFIRM Acc1 to satisfy **both**
   \[
   a_{\rm confirm}\in[3307/36000,\;8707/36000],
   \qquad |a_{\rm confirm}-a_{\rm calib}|\le0.10.
   \]
9. Failure yields `OUT_OF_REGIME_INCONCLUSIVE`. No reselection, substitution or tolerance expansion. Retain the complete registered three-level evaluation.

### Resource enforcement — unchanged and strictly binding

- Peak allocated **≤16.000 GiB** and peak reserved **≤16.000 GiB**, independently enforced.
- Cumulative S1–S5 deadlines remain **60 / 180 / 435 / 650 / 720 seconds**, including retries and teardown.
- Any breach yields `KILL_STOP_RESOURCE_BREACH`.

**All other R28-REV gates remain unchanged**, including frozen \(w=0.23\). For numerical precision, R26's ordered L3 \(T=0.259381\), while \(0.239969\) is its feature-average versus common-pose suppression contrast.

**Read-only review complete. No files modified, Git commands executed, or GPU work initiated.**