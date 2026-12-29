# AUDIT AMENDMENT — `R47-QUAL` (`NO-GO` Disposition Preserved Unmodified)

- **Audited Ledger SHA-256 (100% Preserved Unmodified)**: `ea048474158d8901c0bb013aef161815fac5fb9b31b3631fbcf3e9238ad6d3fd` (`11 / 11` files intact)
- **Audited Preregistration SHA-256 (DENIED RELEASE)**: `a36c35d8998b12b9e74019fb5aad73d4171825d63ccf2be44da0adc341e3816f`
- **Independent Audit Source**: [`rounds/R47/reviews/R47_qual_audit_codex.md`](../../rounds/R47/reviews/R47_qual_audit_codex.md) (`agy-codex` `gpt-6.3-astra --read-only --ephemeral --effort xhigh`, `12m12s`, `0.0` GPU-min)
- **Binding Verdict**: **`NO-GO` — `ALOI-CONFIRM` UNSEALING PROHIBITED (`3 PASS`, `13 FAIL_BLOCKER`)**

## 1. Summary of Binding Audit Disposition
All 11 package digests, 5 governing document digests, 3 DINOv2 model/config/processor digests, CALIB transport parameters (`30/30` betas, `24/24` utilities, `FFCFFCC` route, `0` images), exact rational optical eligibility arithmetic, R28 `int32` bootstrap SHA-256 (`5b8c6692...`), Track 1 7-branch decision table (`12/12`), and Track 2 P2/P3 linear non-inferiority formulas passed independent reconstruction.

However, the hostile `xhigh` audit independently reproduced **16 concrete P0 release blockers (`P0-01` – `P0-16`)** that would have caused immediate production launch failure or invalid/incomplete confirmation evidence had `ALOI-CONFIRM` been unsealed:

1. **P0-01 (Production Launch Crash)**: Relative `--out-root` + `cwd=out_dir` broke `mount_receipt.txt` redirection before runner startup.
2. **P0-02 (Production Import Crash Under Firewall)**: `open_audit_confirm.so` blocked legitimate Hugging Face runtime files (`safetensors-0.8.0.dist-info/METADATA`, `huggingface_hub/utils/_safetensors.py`) located under `var_comm_runtime_20261010/assets/frozen_namespace_v1/`.
3. **P0-03 (Allow-by-Default Gap)**: Unrecognized paths escaped `classify_path()` without `EACCES`; audit logging ignored write errors and did not enforce canonical allowlist containment or exact expected-access verification.
4. **P0-04 (Incomplete Mount & Manifest Binding)**: Missing RO bind mounts for image/model/code/transport paths; weak `mount_receipt.txt` check; missing historical manifest SHA-256 binding, independent rank/class_idx reconstruction, and strict `angle_deg` enforcement.
5. **P0-05 (Artificial Clean Parity & Incomplete Runtime Digests)**: `gal_parity_cos = np.ones(64)` reported synthetic unity as a measured parity statistic; missing immutable runtime digests and explicit parameter dtype check.
6. **P0-06 (Beta Fitter Drift > 1e-12 & NaN Handling)**: Production Brent vs CPU Newton–Raphson drifted up to `1.840e-12 > 1.0e-12`; NaN score matrix yielded `INTERIOR_CONVERGED`; INT8 fit failure omitted from `any_failed_beta_fit`; fixed-gamma alt-pool diagnostic used mask `4` while declaring masks `1,2,4`.
7. **P0-07 (Exact `D=0` Symmetry Tie Failure & Feedback Charge)**: Floating aggregation broke `P(D=0|E) == P(D=0|O)` symmetry (`0.07475713646721303` vs `0.07475713646721278`), flipping `D` action rate by `0.0747571` (`Rep-5` by `0.0661`) on `dc = [-1, +1]`; incomplete feedback charge accounting.
8. **P0-08 (Denominator Failure Precedence & Schema Gaps)**: Zero Gate B point denom crashed downstream dereference; single invalid `0_I` bootstrap draw nulled unaffected `T`/`J` CIs; per-seed/INT8/interleaver denom failures did not propagate cleanly to Priority 2.
9. **P0-09 (Incomplete Wire Schedule, Flush & RS Accounting)**: `PKT_CODEC_FLUSH` unused for 3 flush packets; 1,536-bit RS(3,1) padding not reconciled from 4,608-bit source blocks × 3 blocks; replayer read INT8 cal utilities from NPZ instead of wire bytes, did not regenerate traces (`6c707a1a...`), and did not verify Gate C numeric estimates/CIs.
10. **P0-10 (Calibration Freeze Immutability & Coverage)**: Freeze receipt written overwrite-capable after eval utilities existed, lacked supervisor attestation, and omitted seed-specific & codec decision freezes.
11. **P0-11 (`T2-P1` Slope Subtraction Cancellation)**: Computing slope via `f0 - f1` accepted exact boundary `[1e-12, 1e-12]` as `1.00000024e-12` (`valid=True`).
12. **P0-12 (Disconnected Master Adjudication & Strict Margin)**: Hardcoded `custody_and_resource_ok=True`; ledger finalized before replay/supervisor completion; `find_unexpected_nonfinite` ignored `None` & NumPy arrays; codec fidelity `L95 > -0.005` lacked `STRICT_TOL`.
13. **P0-13 (Watchdog Race & Failure-Path Receipts)**: Stage markers recorded before deadline check (accepting late markers); missing post-scoring lifetime VRAM check, teardown wall check, NaN monitor guards, and guaranteed failure receipts on handshake/query exceptions.
14. **P0-14 (One-Shot Enforcement, Top-Level Queue Accounting & S1 Timing)**: Missing enforceable one-shot lock & ledger-hash gate in supervisor; permitted `--wall-cap-s`/`--extra-runner-arg` overrides in production; top-level `QUEUE.json` itemized breakdown omitted R46; 95 s S1 forecast underestimated actual R46 model+PNG+live-gallery wall time.
15. **P0-15 (Incomplete S5 Archive & Standalone Replay Coverage)**: Missing histogram/posterior/shuffle/`g2,g3,k3` evidence and exhaustive key-exact verification of all 1,110 beta rows, 45 raw controls, all CSV columns, exact-M1, and auxiliary zero-shot outputs.
16. **P0-16 (Synthetic Qualification Gaps)**: Tests omitted production import path, live deadline races, real access-control cause verification, retained evidence, and missing-fit/L2-denom failure paths.

## 2. Corrective Action
All audited `R47-QUAL` files remain preserved unmodified for provenance. **Round 48 (`R48-QUAL2`)** will build a clean, remediated qualification package in a new directory (`experiments/R48-QUAL2_aloi_confirm_remediation/`, `0.0` GPU-min) addressing ALL 16 blockers `P0-01..P0-16`, issue `PREREGISTRATION_R48_ALOI_CONFIRM_v3.md` and a fresh `sha256_ledger.json`, and undergo a new independent `--effort xhigh` audit (`R48-QUAL2-AUDIT`). **`ALOI-CONFIRM` remains 100% SEALED (`0` opens, `0` attempts consumed).**
