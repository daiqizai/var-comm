# R48-QUAL2-AUDIT — Independent hostile pre-unseal audit

## 1. Executive summary

# **Binding verdict — NO-GO**

**R48-C1 is denied authorization to unseal ALOI-CONFIRM.**

The remediation contains genuine improvements. I independently reproduced the complete synthetic raw archive, verified its hashes, and obtained zero numerical drift from the submitted replayer. However, I also established release-blocking defects in scientific definitions, calibration isolation, numerical fitting, exact policy decisions, custody enforcement, execution supervision and replay completeness.

The submitted `10/10 PASS` qualification does not establish readiness for an irreversible confirmation.

### Exact audited versions

| Artifact | Independently verified SHA-256 |
|---|---|
| R48 package ledger | `652a98c9ffffdac7db3e8851bde6f8a9a0849da1d3b3f324e10c88c7234c704d` |
| R48 preregistration v3 | `751c0c6af26a2b0a0366a63dc3ff4a29a00d6e3df3562e0bcff3d86aebf972e0` |
| Preserved R47 ledger | `ea048474158d8901c0bb013aef161815fac5fb9b31b3631fbcf3e9238ad6d3fd` |

**Neither submitted R48 digest receives release approval.**

| Audit measure | Result |
|---|---|
| R48 ledger entries | **11/11 PASS** |
| R47 preserved ledger entries | **11/11 PASS** |
| Governing document digests | **6/7 PASS** |
| DINO checkpoint/configuration/processor | **3/3 PASS** |
| Retained T09 public ledger | **18/18 PASS** |
| Regenerated synthetic raw and wire files | **69/69 exact hashes** |
| Submitted numerical replay on regenerated evidence | **PASS, maximum reported error 0.0** |
| Previous P0 blockers | **4 PASS, 12 FAIL_BLOCKER** |
| Additional P0 findings | **3** |
| Production launch | **DENIED** |
| Scientific confirmation | **NOT_RUN** |
| Audit GPU consumption | **0.0 GPU-min** |
| Confirmation attempts consumed by this audit | **0** |
| Repository modifications | **None** |

### Isolation declaration

I did not open, read, stat, hash or inspect the protected manifest or any protected confirmation image.

I deliberately avoided importing the submitted supervisor because its module-level initialization resolves protected production paths. Supervisor-specific executable checks used isolated function bodies and mocked paths.

The filesystem also prevented creating scratch files under `$TMPDIR`. I performed the numerical reconstruction using memory-backed inputs and disabled Python bytecode writes throughout.

---

## 2. Binding P0 scorecard

The assessment covers the complete release requirement, including integration and failure handling.

| ID | Status | Independent finding |
|---|---|---|
| P0-01 | **PASS** | Absolute canonical attempt paths and retained relative-root T09 execution verified. |
| P0-02 | **PASS** | Frozen HF, Torch and processor imports succeeded under the submitted interposer with CUDA hidden. |
| P0-03 | **FAIL_BLOCKER** | Path-resolution inconsistency, missing-FD behavior, incomplete access verification and insufficiently protected custody logs. |
| P0-04 | **FAIL_BLOCKER** | Five RO mount commands and manifest schema checks exist. Effective mount identity and verification before exposure remain unproved. |
| P0-05 | **PASS** | Genuine production clean-gallery comparison, explicit FP32 parameter assertion and runtime digest collection implemented. Real inference remains NOT_RUN. |
| P0-06 | **FAIL_BLOCKER** | Common Brent settings still produce reproducible discrepancies exceeding `1e-12`, including conflicting boundary classifications. |
| P0-07 | **FAIL_BLOCKER** | Original D=0 counterexample fixed. Other exact mathematical ties still reverse actions, including Full and Six. |
| P0-08 | **FAIL_BLOCKER** | Gate B schema and isolated-draw handling improved. Per-seed bootstrap failures and auxiliary invalid-point handling remain incomplete. |
| P0-09 | **FAIL_BLOCKER** | Codec implementation passes independent full-grid testing. Submitted production and replay verify only one burst at byte level. |
| P0-10 | **FAIL_BLOCKER** | Production extracts 64 evaluation images before calibration freeze. Decision freeze and authentication are incomplete. |
| P0-11 | **PASS** | Direct complementary-mask slopes and strict root/interval boundaries verified. |
| P0-12 | **FAIL_BLOCKER** | Final ownership and ordinary precedence corrected. A verdict-changing provisional-field error survives replay. Null handling remains insufficiently contextual. |
| P0-13 | **FAIL_BLOCKER** | Deadline-before-accept works, but replay is unbounded, stage completion can escape checking, and finalization lacks guaranteed failure closure. |
| P0-14 | **FAIL_BLOCKER** | Override rejection and arithmetic pass. Signed authorization, global one-shot exclusion, idle GPU qualification and conservative runtime admission remain insufficient. |
| P0-15 | **FAIL_BLOCKER** | Genuine substantial numerical replay exists. Mandatory scientific fields, policy decisions, custody and final adjudication remain incompletely verified. |
| P0-16 | **FAIL_BLOCKER** | Genuine live tests exist. Coverage misses release-critical paths and the suite indirectly resolves protected production locations. |
| **P0-17 NEW** | **FAIL_BLOCKER** | Registered R28 `g2` and `g3` definitions have been changed. All 36 retained diagnostic rows disagree. |
| **P0-18 NEW** | **FAIL_BLOCKER** | Preregistration contains an invalid 63-character governing digest. |
| **P0-19 NEW** | **FAIL_BLOCKER** | Module initialization violates the required preauthorization isolation boundary, including synthetic qualification. |

All source line references below are relative to `experiments/R48-QUAL2_aloi_confirm_remediation/` unless otherwise indicated.

---

## 3. Integrity and scientific lock

### 3.1 Package integrity — PASS

I verified byte counts and SHA-256 for every ledger entry, compiled the Python sources in memory, and checked the C source with strict warnings.

| Artifact | Bytes | Result |
|---|---:|---|
| `PREREGISTRATION_R48_ALOI_CONFIRM_v3.md` | 29,419 | PASS |
| `QUALIFICATION_REPORT.md` | 14,839 | PASS |
| `calib_transport_bundle.json` | 3,861 | PASS |
| `confirm_core_v2.py` | 63,158 | PASS |
| `open_audit_confirm_v2.c` | 14,809 | PASS |
| `open_audit_confirm_v2.so` | 21,792 | PASS |
| `replay_r48_confirm.py` | 44,880 | PASS |
| `run_r48_confirm.py` | 89,928 | PASS |
| `supervisor_r48_confirm.py` | 45,586 | PASS |
| `synthetic_qualification_results.json` | 4,024 | PASS |
| `test_r48_qual2.py` | 30,543 | PASS |

All eight executable/bundle digests printed in the preregistration match their actual artifacts.

I repeated the R48, R47 and T09 integrity checks at the end of the audit.

### 3.2 P0-18 — Governing digest mismatch

`PREREGISTRATION_R48_ALOI_CONFIRM_v3.md:16` contains the following R46 amendment digest.

```text
2b33685cb07604205f2fcab88ecfe31a0671bd205af2e94345c65421d6c4ec8
```

It contains **63 hexadecimal characters**.

The actual R46 `AUDIT_AMENDMENT.md` digest is:

```text
2b33685cb07604205f2fcab88ecfe731a0671bd205af2e94345c65421d6c4ec8
```

The `7` following `ecfe` is missing from v3.

The other six governing documents match exactly. The R47 amendment and original ledger are preserved.

**Required correction:** Repair the governing reference and issue a new prospective registration and ledger.

### 3.3 CALIB parameter transport — PASS

Verified bundle digest:

```text
d6e2f65195ad30d46e2ec28dd0f50b00a44fac48430406d10af7ca977175c3dc
```

Independent reconstruction from the authorized R46 CSV and NPZ produced:

| Verification | Result |
|---|---|
| `contains_images` | `false` |
| R46 source artifact hashes and lengths | Exact |
| Transported betas | 30/30 exact |
| FA, CP and hybrid utilities | 24/24 exact |
| Calibration differences for `110` and `101` | Reproduced |
| Primary route | `FFCFFCC` |
| Primary static action | `AAB` |
| R47 bundle equality | Exact |

### 3.4 Scientific thresholds and decision functions

I verified the following preserved components.

- Exact rational reference `6007/36000` and CALIB reference `5972/36000`.
- Inclusive eligibility band `[3307/36000, 8707/36000]`.
- Inclusive CALIB shift limit `1/10`.
- Primary `L2`, spacing `60°`, pair `110`, `H=16`.
- Track 1 weight `0.23` and Track 2 weight `0.20`.
- All twelve Track 1 combinations against the seven registered outcomes.
- Track 2 P1's six strict comparisons.
- P2 effect thresholds `0.0020` and `0.0010`.
- P3's positive denominator, uncapped retention ratio and paired linear noninferiority interval.
- P4's suppression, alignment, interaction, control and identity thresholds.
- Strict numerical comparison margin `1e-12`.

Independent exact eligibility tests:

| Input | Decision |
|---|---|
| `3306/36000` | Reject |
| `3307/36000` | Accept |
| `8707/36000` | Accept |
| `8708/36000` | Reject |
| Absolute shift `3600/36000` | Accept shift criterion |
| Absolute shift `3601/36000` | Reject shift criterion |
| Two-way and three-way classification ties | Exact `5/12` |

Independently regenerated bootstrap digest:

```text
5b8c66920d5ba0503a6b1c04814c78c467d3adc54354a6aa3a8fe6a22e79dfba
```

Independently regenerated 576,000-slot trace digest:

```text
6c707a1a91ac68d964ec6b38f2a64010a3e58f9578d43547232e472afd20a5e3
```

Both match.

The claim of **zero scientific alteration** nevertheless fails under P0-17.

### 3.5 P0-17 — Changed `g2` and `g3` definitions

This is a substantive new scientific defect.

Historical `experiments/R28-C1_aloi_phaseb_dinov2/run_r28_c1.py:711–719` defines:

\[
g_2=\frac{u_2-u_1}{u_1},\qquad
g_3=\frac{u_3-u_2}{u_1},
\]

\[
\kappa_3=1-2g_2+g_3.
\]

The submitted `run_r48_confirm.py:1159–1164` instead exports:

\[
g_2=\frac{u_2}{u_1},\qquad
g_3=\frac{u_3}{u_1},
\]

and checks a correspondingly altered identity.

I independently executed the historical R28 `summarize_utility_vector` function against the retained T09 object records.

Example from synthetic L2 `feature_avg__subset_beta`:

| Quantity | Registered R28 | Submitted R48 |
|---|---:|---:|
| `g2` | 0.886057928139 | 1.886057928139 |
| `g3` | 0.706749753553 | 2.592807681692 |
| `κ3` | −0.065366102725 | −0.065366102725 |

Across all 36 exported configurations:

| Quantity | Rows exceeding `1e-12` |
|---|---:|
| `g2` | **36/36** |
| `g3` | **36/36** |
| `κ3` | 0/36 |

Maximum absolute `g3` discrepancy was approximately **2.01843617**.

This defect survives the submitted zero-error replay because the diagnostic fields are never numerically reconstructed by the replayer.

**Required correction:** Restore the historical incremental definitions and independently verify the original identities in both runner and replay.

---

## 4. Custody, firewall and production startup

### P0-01 — PASS

`supervisor_r48_confirm.py:440–475,374–379` correctly establishes absolute canonical paths before creating the attempt directories and constructing receipt redirections.

The retained T09 command used:

```text
--out-root rel_out_t09
--raw-root rel_raw_t09
--synthetic-dir fixture
```

Its final output directory and raw directory are absolute. The mount receipt exists, matches its recorded digest, and contains the five synthetic RO inputs.

The original relative-path startup defect is closed.

### P0-02 — PASS

I exercised the submitted `.so` using the frozen Python interpreter, the NumPy overlay, CUDA hidden, offline HF settings and temporary-directory cache redirection.

Successful live imports included:

- NumPy 2.2.6
- SciPy 1.15.3
- Pillow 12.2.0
- PyTorch 2.11.0+cu128
- Transformers 5.12.1
- Safetensors 0.8.0
- Hugging Face Hub 1.21.0
- `AutoModel` and `AutoImageProcessor`

The local processor instantiated successfully. The import probe produced zero unexpected denials.

The retained T02 log independently contains four successful records and fifteen blocked records.

All three checkpoint hashes match their registration.

The supervisor redirects `TMPDIR`, `HOME`, `XDG_CACHE_HOME`, `CUDA_CACHE_PATH`, `TORCH_HOME` and `HF_HOME` at lines 562–569.

Actual CUDA inference was not independently executed.

### P0-03 — FAIL_BLOCKER

**Evidence:** `open_audit_confirm_v2.c:60–100,147–210,254–326` and `supervisor_r48_confirm.py:165–229,524–589`.

The submitted interposer genuinely defaults to denying unrecognized paths. Several important behaviors passed live testing.

| Probe | Observed |
|---|---|
| Ordinary synthetic unauthorized path | `EACCES` |
| Retained synthetic symlink escape | `EACCES` |
| Ordinary parent traversal | `EACCES` |
| Oversized audit path | 4,095-byte record ending `[TRUNCATED]` |
| Invalid positive audit FD | Process aborted, return code `−6` |
| Missing audit FD | **Successful authorized open without audit record** |
| Ordinary RO directory open | **Incorrect `EACCES`** |

Four material defects remain.

**1. Canonicalization does not preserve actual filesystem resolution.**

The classifier collapses parent components lexically before resolving symbolic links, then executes the original pathname.

I confirmed the discrepancy using an in-memory synthetic link graph. The classifier's normalized target and the filesystem-resolved target can differ. Existing-target permission checks also occur separately from the actual open.

**2. Logging is optional when the FD is absent.**

Line 275 silently returns success for a negative audit FD. The live missing-FD probe confirmed this.

**3. The verifier does not authenticate the expected PNG set.**

I supplied 7,200 distinct arbitrary synthetic names under a mock authorized directory.

```text
verify_open_audit_log -> (True, [])
```

Adding an unexpected non-PNG file under the same directory also passed.

For an execution-failure return code, even duplicated PNG reads were ignored by the count exception.

**4. Supervisor evidence remains writable within the child's output grant.**

The child's RW allowlist covers the directory containing the supervisor receipts, external audit log, mount receipt and monitor. A hash chain does not establish independent custody if the producing process can replace the evidence.

An additional implementation defect exists at line 100. `O_TMPFILE` overlaps `O_DIRECTORY` on this platform by `65536`, causing legitimate directory reads to be classified as writes.

**Required correction:** Establish filesystem-enforced containment, require a valid logging channel, protect supervisor evidence independently, validate the exact authorized access set and correct write-flag classification.

### P0-04 — FAIL_BLOCKER

Both mount-builder branches were exercised with entirely mocked filesystem paths.

The following components are present:

- Private mount and network namespace.
- Production manifest preservation through a temporary bind.
- Manifest-directory tmpfs.
- Manifest RO bind and tmpfs RO remount.
- All five requested RO input remounts.
- Absolute mount-receipt path.

The historical manifest digest in `R28_audit_C1_codex.md:42` matches the code constant exactly:

```text
a63f04267abe5a1a099b292a9607e0c119c05d22983d8b659a11741a6edc512a
```

I verified the historical custodian source digest and independently reconstructed the ranking procedure without inspecting the protected manifest.

The simulated 7,200-record production validation loop performed exactly one payload read per synthetic record. Missing angle, incorrect class, object-ID string, canonical path, byte count and digest were rejected.

However:

- Mount verification occurs at supervisor lines 803–805, **after child execution and replay**.
- The parser accepts an unrelated filesystem mounted RO at an expected target.
- It accepts `rw` mount options when the superblock reports `ro`.
- It does not establish the original bind source or effective mount hierarchy.
- The nested transport bundle is mounted before its enclosing code directory. The retained mount IDs show both mounts sharing the original parent, so the receipt alone does not establish visibility of the nested bind after the enclosing overmount.
- The manifest is hashed and parsed through separate file reads at runner lines 186–187.

**Required correction:** Complete effective mount/source verification before releasing the child to read confirmation material. Authenticate and parse the same manifest byte buffer, and verify distinct physical image identities.

### P0-05 — PASS

Production `run_r48_confirm.py:263–304,388–408` implements:

- Checkpoint/configuration/processor digests.
- Explicit parameter dtype verification.
- TF32 disabled.
- Highest FP32 matmul precision.
- Genuine 2,400-image live HF gallery extraction.
- Actual 64-image clean parity against both comparison pipelines.
- Per-sample evidence and runtime module digests.

The synthetic receipt correctly identifies its own provenance as `SYNTHETIC_CLEAN_GALLERY_FIXTURE`.

The production implementation is present. Genuine confirmation-image parity remains **NOT_RUN**.

### P0-19 — Protected metadata resolution before authorization

`supervisor_r48_confirm.py:52–53` constructs the production paths with module-level `os.path.realpath()`.

Consequently, importing the supervisor attempts production-path resolution before:

- Argument parsing.
- Authorization verification.
- One-shot lock acquisition.
- Synthetic/production mode selection.
- Mount isolation.

`test_r48_qual2.py:58` imports that supervisor. Its synthetic mount builder also includes the real production directory at lines 328–335.

The test file itself contains zero direct protected dataset path literals. Its imported execution path does not satisfy the requested isolation rule.

**Required correction:** Remove all production-path resolution from module initialization and synthetic execution. Keep the protected namespace inaccessible until the authorized production boundary.

---

## 5. Numerical and statistical verification

### P0-06 — FAIL_BLOCKER

Both fitting implementations use the registered:

```python
brentq(grad, 1e-4, 100.0, xtol=1e-13, rtol=1e-13)
```

I verified the following fixes.

- NaN and positive/negative infinity return `FAILED_NONFINITE`.
- Flat scores select the lower bound.
- Correctly directed scores select their expected bound.
- INT8 failed fits enter the execution-failure path.
- Fixed-gamma diagnostics use all three singleton masks.
- Deduplicated synthetic singleton and `0_D` arrays reconstruct exactly.

The remaining defect is the numerical reduction contract.

I extracted the actual production `fit_beta_any` function at runner lines 525–559 and executed its Torch operations on CPU. I compared it with `confirm_core_v2.py:545–599`.

For a reproducible `(7200,100)` balanced-label fixture, each row has one elevated logit. With `h` correct maxima and target optimum \(b_*\), the elevated value was:

\[
s=\frac{\log(99h/(7200-h))}{b_*}.
\]

| Correct maxima | Target optimum | Torch result | NumPy result | Absolute discrepancy |
|---:|---:|---:|---:|---:|
| 73 | 70 | 69.999999999962 | 69.999999999948 | **1.384e−11** |
| 74 | 70 | 70.000000000130 | 70.000000000007 | **1.228e−10** |
| 100 | 70 | 70.000000000004 | 69.999999999999 | **4.945e−12** |
| 73 | 99.999999999 | 99.999999998794 | 100.000000000000 | **1.206e−9** |

The final case also produced different discrete statuses:

```text
Torch    INTERIOR_CONVERGED
NumPy    BOUND_UPPER
```

These are CPU demonstrations of the actual two mathematical implementations. CUDA-specific deviation remains unmeasured.

The identical Brent tolerances do not guarantee the registered absolute replay tolerance when the gradient reductions differ.

**Required correction:** Use a reproducible common numerical reduction for authoritative fitting and boundary classification. Requalify both interior and boundary-conditioned cases without relaxing `1e-12`.

### P0-07 — FAIL_BLOCKER

Independent integer convolution reproduced the registered Full and D likelihood tables.

| H | Histograms | Six states | Full accuracy | Six accuracy |
|---:|---:|---:|---:|---:|
| 4 | 330 | 329 | 0.743652344 | 0.740356445 |
| 8 | 6,435 | 6,105 | 0.825058007 | 0.784055608 |
| 16 | 245,157 | 194,769 | 0.907321394 | 0.781696528 |

The requested original counterexample passes.

```text
P(D=0|E) − P(D=0|O) = 0.0

dc = [-1,+1]
r_D = [0.1402953199102588, 0.9344618165569547]
```

Rep-5 accounting is correct:

- Five reverse-link bits per H16 block.
- BSC probability `0.20`.
- Exact majority error `181/3125 = 0.05792`.
- Posterior redecision implemented.
- No forward-payload reduction.

**Other exact ties still fail.**

The integer weights are converted to binary64 before the decisive matrix multiplication at core lines 373–380.

| Calibration differences | Exact D rates | Submitted D rates | Maximum error |
|---|---|---|---:|
| `[-1,3]` | `[0.258463, 0.973851]` | `[0.140295, 0.934462]` | **0.118168** |
| `[-9,1]` | `[0.026149, 0.741537]` | `[0.008862, 0.585951]` | **0.155587** |

For `[-1,3]`, the exact D=−1 numerator is zero. The floating score is `−1.3877787807814457e−17`, selecting the wrong action.

I independently enumerated all 245,157 H16 histograms with integer Six-Stat aggregation. The `[-9,1]` Six decision exhibited a maximum rate error of **0.005737168**.

A Full likelihood tie using `[-1,33]` exhibited a maximum rate error of **0.042026417**.

**Required correction:** Preserve exact likelihood comparisons through the final action decision for Full, Six and D, including nonzero likelihood-ratio ties. Verify resulting shuffle and feedback rates.

### P0-08 — FAIL_BLOCKER

Independent injection into `evaluate_track1_gate_b` verified the principal local repairs.

| Hostile condition | Result |
|---|---|
| Zero point denominator | Complete schema, no crash |
| Negative point denominator | Complete schema, no crash |
| Point denominator exactly `1e-12` | Rejected |
| One invalid `0_I` bootstrap draw | Only affected control intervals null |
| Valid `T/R/A/B/J` intervals | Preserved exactly |
| Zero INT8 calibration denominator | Rejected |
| Zero interleaver denominator | `INTERLEAVER_DENOM_INVALID` |
| Zero individual calibration/evaluation seed point | Rejected |

Historical R46 reconstruction also reproduced:

- L2 maximum invalid draws `0`.
- L3 maximum invalid draws `1`.
- M1 maximum invalid draws `283`.
- L2 `T = 0.292695544370`.
- L2 `J = −0.094327236498`.

Remaining integration defects:

1. Core lines 828–829 discard the bootstrap denominator counts returned by individual seed evaluations. A deliberately invalid seed-specific bootstrap draw produced `valid_denom=True` and `n_nonpos_u1_boot=0`.

2. A nonpositive auxiliary M1 control point generates intentional null estimates that `find_unexpected_nonfinite` rejects, including `K_I0_0I`, `T_0I` and `T_60_minus_T_0I`.

3. Runner lines 1042–1045 divide directly by the `0_D` singleton mean before applying the general denominator policy.

**Required correction:** Propagate all required denominator failures, distinguish valid auxiliary undefined quantities from execution failures, and eliminate unguarded normalized calculations.

### P0-11 — PASS

The direct complementary-mask implementation closes the original cancellation defect.

| Test | Result |
|---|---|
| `[1e−12,1e−12]` | Rejected |
| `[1.001e−12,1e−12]` | Rejected using isolated slope injection |
| `[1.001e−12,1.001e−12]` with valid roots | Accepted |
| Negative slopes | Rejected |
| Collapsed roots | Rejected |
| Roots `3.25,3.75` | Rejected |
| Equality in each of six T2-P1 inequalities | All rejected |

The asymmetric slope case requires injection because the registered E/O singleton marginals are identical.

### Additional Track 2 verification

Applying the submitted core to historical R46 CALIB object records reproduced:

| Metric | Recomputed |
|---|---:|
| Hybrid Full−Static | 0.008064861907 |
| Hybrid Full−Six | 0.002638542363 |
| D retention | 0.977074468848 |
| NI margin | 0.000218351852 |

Direct object-index bootstrap reconstruction of the paired linear NI interval agreed within `1.31e−18`.

A perturbed case retained all draws, including 3,363 nonpositive Full-gain draws. The paired NI interval agreed within `5.29e−19`.

A zero Full-gain case correctly returned a null retention ratio and failed P3.

---

## 6. Codec, freeze and adjudication

### P0-09 — FAIL_BLOCKER

The revised packet implementation is substantially improved.

I independently examined all 7,200 synthetic packet headers and payload CRCs, and verified rejection of eight separate corruption cases.

The regenerated full trace test produced:

| Quantity | Verified |
|---|---:|
| Bursts | 24,000 |
| Paired channel slots | 576,000 |
| Completed interleaved frames | 552,000 |
| Flush positions | 72,000 |
| Data packets per burst | 69 |
| Flush packets per burst | 3 |
| Wire bits per burst | 451,584 |
| Effective mask mismatches | 0 |

I exercised the submitted schedule verifier across **all 24,000 regenerated synthetic bursts**.

The analytical RS accounting also reconciles:

\[
768\times2\times3=4608,
\]

\[
(4608+1536)\times3=18432\text{ bits}.
\]

The production coverage defect remains at:

- `run_r48_confirm.py:1073–1080`
- `replay_r48_confirm.py:345–351`

Both select seed `2401`, realization zero, object zero and episode zero.

The submitted production/replay byte-level schedule verification therefore covers **1 of 24,000 bursts**, approximately `0.00417%`.

Both calibration and evaluation wire streams do enter feature-average reconstruction across all five seeds. The INT8 common-pose comparison still originates from exported raw scores.

**Required correction:** Verify all registered packet-to-slot assignments from persisted bytes, including every realization, object and episode, with complete byte-level evidence and a measured runtime allowance.

### P0-10 — FAIL_BLOCKER

This is an unequivocal violation of the stated two-phase lock.

`run_r48_confirm.py:412–430` performs degraded parity inference using:

```python
[(r, v) for v in (2, 20, 38, 56) for r in range(16)]
```

All four view indices satisfy `v % 3 == 2`.

Consequently, **64 evaluation images undergo feature extraction before calibration freeze**.

They are processed under four parity configurations before S1 completes. The freeze is written much later at lines 949–955, while its payload declares:

```python
eval_views_extracted_or_scored=False
```

The ordinary evaluation scoring loop does begin after acknowledgement. That does not establish the stronger zero-eval-extraction guarantee.

#### Retained freeze evidence

The T09 freeze file has actual mode `0444`. Its digest is:

```text
b1ea4e712f1a6e676e2b12da9c410140d74d911be30590ade6a53da03b5812dd
```

The seven-entry supervisor chain verifies exactly.

| Event | Monotonic seconds |
|---|---:|
| S1 completion | 5.195635 |
| `CAL_POLICY_FREEZE_ATTESTED` | 368.285572 |
| S2 completion | 368.347330 |
| S3 completion | 656.982314 |
| S4 completion | 663.177980 |
| Supervisor completion | 845.234084 |

The attestation is genuine. Its coverage is incomplete.

- Per-seed receipts omit decision bitmaps.
- Horizon receipts contain selected rates without decision bitmaps.
- Pooled decision dictionaries omit Six-Stat actions.
- The complete fitted beta and policy set is not authenticated by the freeze.
- The supervisor checks non-writability rather than exact `0444`.
- The child accepts acknowledgement-file existence without validating the acknowledged digest.
- Replay compares the freeze digest to the child summary without independently verifying the supervisor chain.

**Required correction:** Move registered evaluation-view parity extraction after the authenticated freeze. Freeze all fitted decisions and identifiers, authenticate the exact mode and digest independently, and recheck the attestation against finalized evidence.

### P0-12 — FAIL_BLOCKER

The architectural separation is materially improved.

- The runner emits provisional results.
- The supervisor owns the final adjudication.
- The public ledger is generated after adjudication.
- All eight pure custody/execution/eligibility precedence combinations passed.
- T10 parity failure and NaN fitting failure both produced child `RC=10` and Priority 2.

The corrected Gate C margin passed hostile tests.

| Fidelity lower endpoint | Decision |
|---|---|
| `−0.005 + 5e−13` | Reject |
| `−0.005 + 2e−12` | Accept |

#### Verdict-changing replay omission

The replayer reconstructs Gate B from the NPZs and compares its CSV fields. It does not compare the complete reconstructed Gate B object against the provisional JSON consumed by supervisor lines 845–849.

I executed the relevant numerical replay sections with isolated in-memory alterations.

The following changed field survived those comparisons:

```text
gates.gate_b.L2.classification
```

The resulting Track 1 adjudication changed from:

```text
TRACK1_PHASE_B_TRANSFER_FAILURE
```

to:

```text
TRACK1_MECHANISM_WITHOUT_FROZEN_W_POLICY
```

The exercised numerical comparison sections still reported `max_err=0.0`.

No retained artifact was modified.

#### Nonfinite and null validation

Ordinary floating NumPy NaN arrays, scalar infinity and unexpected leaf `None` values were rejected.

The validator nevertheless accepted:

- An unconditional null `F_minus_S`.
- A null L2 interval under an inherited `valid_denom=False` flag.
- An object array containing `None` and NaN.

Additionally, a runner-detected lifetime VRAM breach uses the generic execution exception. An externally missed resource breach can therefore enter Priority 2 instead of Priority 1.

**Required correction:** Adjudicate from fully verified reconstructed scientific objects, enforce path-specific nullable schemas, and distinguish resource exceptions from execution-integrity exceptions.

---

## 7. Watchdog, authorization and timing

### P0-13 — FAIL_BLOCKER

The principal watchdog correction works.

I executed the actual supervisor polling-loop body in memory against mocked clocks, processes and marker files.

| Condition | Observed |
|---|---|
| S1 first observed at 420.0001 s | Killed |
| Child S1 timestamp 420.1 s | Killed |
| S1 at exactly 420.0 s | Accepted |
| NaN handshake drop | Rejected |
| NaN monitor gap | Rejected |
| NaN peak memory | Rejected |

The retained T08 receipts independently show:

```text
STAGE_S1_CAP_BREACH at 1.042826 s
child_returncode = -9
total_wall_s = 1.0602
precedence_level = 1
overall_status = INVALID_OR_KILL_STOP
```

The post-scoring synchronized lifetime GPU-memory assertions exist at runner lines 1111–1116. The bounded `proc.wait(timeout=15.0)` and secondary timeout also exist.

Remaining blockers:

1. The stage loop ends when `proc.poll()` reports exit. Missing or late final markers need not be processed.
2. `evaluate_supervisor_custody` never requires successful completion of all four preceding stage markers.
3. Replay at supervisor lines 794–797 uses `subprocess.run` without a timeout or independently enforced shutdown margin.
4. Replay launch, postprocessing, JSON parsing, final adjudication and ledger generation lie outside the principal exception-closure block.
5. Final wall accounting is sampled before the final receipts, ledger and cleanup.
6. The external timer begins after supervisor imports, authorization and substantial setup.

**Required correction:** Independently supervise the entire execution lifetime, including imports, stage transitions, replay and teardown. Require complete ordered stage evidence and bounded failure accounting on every exit path.

### P0-14 — FAIL_BLOCKER

#### Verified improvements

The isolated actual argument guards returned exit code `2` for all three production overrides, missing authorization and incorrect production PNG count.

The live queue reconciles exactly using decimal arithmetic.

| Item | GPU-min |
|---|---:|
| Itemized sum | 179.6960 |
| Registered used | 179.696 |
| Remaining | 180.304 |
| Maximum proposed charge | 25.000 |
| Remaining after maximum charge | 155.304 |

The queue correctly binds both submitted digests and remains `blocked_pending_r48_qual2_xhigh_go`.

#### Authorization defects

`supervisor_r48_confirm.py:383–410,448–458` does not establish the claimed signed approval.

- No signature verification or independently trusted approval authority exists.
- Critical checks rely on Python `assert`.
- Approval does not establish that the queue has transitioned to an authorized state.
- Available memory alone does not certify an idle A800, device identity or exclusive ownership.
- The consumption lock resides under a caller-selectable output root. Exclusivity is local to that root.
- The runner itself lacks an authenticated supervisor admission requirement before protected input handling.
- A compute-charge receipt does not itself establish committed queue accounting.

The atomic file-creation operation is correct within its selected directory. Its scope is insufficient for a global one-shot claim.

#### Timing forecast

The registered caps are correctly represented.

| Stage | Cap | Forecast |
|---|---:|---:|
| S1 | 420 s | 218 s |
| S2 | 780 s | 480 s |
| S3 | 1,200 s | 920 s |
| S4 | 1,350 s | 980 s |
| S5 | 1,500 s | 1,100 s |

Historical R46 evidence verifies:

- Model and handshake at `93.61 s`.
- PNG verification/preprocessing `70.84 s`.
- Final seed at `873.3 s`.
- Supervisor completion at `889.187261 s`.

The additional 53-second full-gallery estimate is a forecast. R46 used an existing clean-gallery cache.

The retained T09 synthetic run gives the following measured replay-plus-final-stage tail.

\[
845.2341-663.1339=\boxed{182.1002\ {\rm s}}.
\]

| Scenario | Estimated finish |
|---|---:|
| Forecast S4 completion at 980 s | 1,162.1 s |
| S4 completion at its permitted 1,350 s | **1,532.1 s** |
| Latest S4 completion retaining 30-second margin | **1,287.9 s** |

The T09 qualification's additional standalone replay and surrounding test overhead consumed approximately 167 seconds.

My memory-backed replay with six threads consumed approximately 216 seconds. That measurement is a separate CPU qualification and cannot establish production disk performance.

The retained evidence does not substantiate a safe 1,500-second cumulative guarantee. The supervisor's unbounded replay makes the failure operationally significant.

**Required correction:** Bind authentic independent approval, enforce a fixed experiment-wide consumption registry, verify actual GPU identity and availability, and qualify conservative measured replay admission within the unchanged authorized budget.

---

## 8. S5 archive and exhaustive replay

### P0-15 — FAIL_BLOCKER

This audit independently established that the synthetic numerical qualification is genuine.

The original T09 raw directory is empty because `test_r48_qual2.py:432` deletes the raw attempt after testing.

I regenerated the raw archive using the deterministic synthetic fixture, seed `48001`, level noise `0.60`, the registered degradation-independent synthetic generation procedure, and memory-backed NPY/NPZ/wire serialization.

### Independent reconstruction results

| Evidence | Verified |
|---|---:|
| Gallery, factorial, INT8, bootstrap, trace and operator files | 54/54 |
| INT8 calibration/evaluation wires and metadata | 15/15 |
| Raw numerical bytes | 10,163,106,550 |
| Wire and metadata bytes | 56,478,720 |
| Total reconstructed bytes | **10,219,585,270** |
| Exact retained SHA-256 matches | **69/69** |

I then executed the submitted replayer against the regenerated bytes and retained public artifacts using memory-backed file adapters and six threads.

It returned:

```text
EXHAUSTIVE_REPLAY_PASS: max_err=0.000e+00 <= 1.0e-12
raw_files=54
beta_rows=1110 (ALL 45 RAW + 5 INT8 REFIT)
wire_to_gatec_cal_eval=EXACT
twoaxis_rows=270
```

Additional independent public-record checks established:

- 1,110 beta rows with 16 columns.
- Three decomposition rows with 39 columns.
- 270 two-axis rows with 26 columns.
- All 450 public NPZ array entries available.
- Maximum fixed/subset singleton utility discrepancy `4.996e−15`.
- Maximum accuracy discrepancy `0.0`.
- Maximum fixed log-opinion versus independent-pose discrepancy `2.220e−15`.
- Maximum tested `0_D` κ3 error `4.441e−16`.
- Original retained Gate B, Track 2 and final master objects agree with recalculation.
- Original retained per-seed and horizon policy rates agree with recalculation.

These successful checks establish extensive internal consistency.

### Remaining coverage defects

| Required evidence | Actual replay coverage |
|---|---|
| Complete provisional Gate B JSON | Missing direct equivalence check |
| Exact-M1 diagnostic | Only Gate B classification and `T` explicitly checked |
| Gate A controls and criteria | Selected metrics and verdict fields |
| Gate C and interleaver evidence | Selected numbers, intervals and verdicts |
| `g2/g3/κ3` diagnostics | Nonfinite scan, no numerical reconstruction |
| Per-seed freeze | Full rates checked, Six and calibration differences omitted |
| Horizon freeze | Frozen receipt contents omitted |
| H4/H8/H16 operators | Selected reduced arrays, incomplete histogram/aggregation evidence |
| Track 2 | Selected P1–P3 fields and verdict, incomplete P4 and root objects |
| Auxiliary zero-shot | Three numerical contrasts |
| Wire manifest | Count and supplied names, incomplete independent expected identity checks |
| Final adjudication | Optional, selected master fields using supplied custody flags |
| Supervisor custody chain | No independent reconstruction |
| Public ledger | Listed entries verified, complete expected-key equality absent |

Further, `--write-receipt` skips final-adjudication verification. The external replay accepts absence of `FINAL_ADJUDICATION.json` because the final block is conditional.

The retained T09 public ledger itself verifies exactly:

```text
324b01bc038eb1a1e44be79cb15528748055a926ca218288b0bd417b77a2c8e8
```

**Required correction:** Define and enforce an exhaustive versioned schema, independently reconstruct every scientific and categorical result consumed by adjudication, verify finalized custody evidence, and preserve the qualification raw archive.

---

## 9. P0-16 — Synthetic qualification review

The suite contains genuine executable tests. The retained receipt summary matches the registered summary exactly.

The four retained supervisor chains and applicable ledgers were independently verified for T08, T09 and both T10 failure attempts.

Nevertheless, the following deficiencies remain:

- T01 verifies rank-list length and uniqueness without independently checking the actual 100 assigned ranks.
- T04 accepts any Track 1 string beginning with `TRACK1_`. It does not verify the exact twelve outcomes.
- T05 omits several boundary cases advertised in its module description.
- T06 uses a single favorable Brent comparison and misses the reproduced numerical counterexamples.
- T08 exercises an overdue sleeping child, without a successful-exit marker race, bounded replay timeout or universal one-shot exclusion.
- T09 generates synthetic evaluation embeddings before freeze and skips production parity execution.
- T10's four tamper cases omit verdict-changing provisional JSON and scientific diagnostics.
- The suite deletes its retained raw evidence and begins by recursively deleting an existing retention directory.
- Importing the supervisor indirectly resolves actual protected production locations.

The qualification suite should not be executed unchanged under the user's current isolation requirements.

---

## 10. Commands and verification methodology

The following are representative exact shell commands and Python checks executed from the project root. Larger numerical harnesses were supplied through standard input and executed in memory.

```bash
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

pkg=experiments/R48-QUAL2_aloi_confirm_remediation
old=experiments/R47-QUAL_aloi_confirm_preunseal

sha256sum "$pkg"/{sha256_ledger.json,PREREGISTRATION_R48_ALOI_CONFIRM_v3.md} \
  "$old"/sha256_ledger.json

gcc -fsyntax-only -O2 -Wall -Wextra -Werror \
  "$pkg"/open_audit_confirm_v2.c

sha256sum experiments/R46-C1_aloi_calib_remediation_lock/AUDIT_AMENDMENT.md

sha256sum rounds/R28/manifests/prepare_r28_c1_aloi_custodian.py
```

Frozen executable:

```text
<FROZEN_RUNTIME>/envs/frozen_visual_py310/bin/python
```

Python invocation pattern:

```bash
"$py" -I -B - "$pkg" "$old" "$rcpt" "$t09" \
  "$cache/py_overlay_r19" <<'PY'
# In-memory audit harness supplied through stdin.
PY
```

Ledger validation:

```python
for fn, meta in ledger.items():
    assert "/" not in fn
    data = (directory / fn).read_bytes()
    assert len(data) == meta["bytes"]
    assert hashlib.sha256(data).hexdigest() == meta["sha256"]
```

Independent bootstrap generation:

```python
idx = np.random.Generator(np.random.PCG64(20261229)).integers(
    0, 100, (20000, 100), dtype=np.int32
)
digest = hashlib.sha256(idx.astype("<i4").tobytes()).hexdigest()
```

Independent trace generation:

```python
rng = np.random.Generator(np.random.PCG64(280401))
laws = [[11,1,1,3,1,3,3,9], [9,3,3,1,3,1,1,11]]

traces = np.concatenate([
    np.searchsorted(
        np.cumsum(law) / 32,
        rng.random((5,3,100,8,24)),
        side="right"
    )
    for law in laws
], axis=3).astype(np.uint8)
```

Other executed checks included:

- Live `LD_PRELOAD` runtime import, synthetic access-denial, truncation and logging-FD probes.
- Integer dynamic programming for independent Full/D likelihood verification.
- Independent enumeration of all H16 Six-Stat histograms.
- Actual production Torch fitting function extracted through Python AST and exercised on CPU.
- Isolated watchdog, CLI, mount-table and synthetic manifest validation tests.
- Full 69-file deterministic synthetic archive reconstruction.
- Submitted replayer execution against regenerated memory-backed bytes.
- Full 24,000-burst schedule verification.
- Historical R28 scientific diagnostic reconstruction.
- In-memory tamper tests against the actual replay comparison sections.

I did not run the production supervisor, access protected data, allocate a GPU, modify repository files, execute Git operations or create an authorization record.

---

## 11. Non-blocking advisory findings

| Priority | Finding |
|---|---|
| P1 | `-B` prevents new bytecode writes but permits existing unledgered bytecode imports. Current cached code objects compared equal to source compilation. Future release execution should eliminate this dependency. |
| P1 | The pair-selection tolerance implementation can produce a lower-priority candidate in a chained near-tie. This affects descriptive selection rather than the fixed primary pair. |
| P1 | Runtime provenance records Python and package initialization files. Full native library and CUDA runtime authentication remains incomplete. |
| P2 | The reported `1,012.2 s` T09 duration includes a second external replay. The supervised attempt itself lasted `845.2341 s`. Report these separately. |

---

## 12. Mandatory remediation and authorization disposition

Before another release review, require the following minimum corrections.

1. **Restore scientific definitions.** Correct R28 `g2/g3` normalization and the malformed governing hash. Preserve all registered thresholds and hypotheses.
2. **Restore strict custody.** Eliminate preauthorization protected-path resolution, independently protect supervisor evidence, verify effective mounts before access and enforce exact authorized accesses.
3. **Restore calibration separation.** Move evaluation-view parity behind the complete authenticated calibration freeze.
4. **Repair numerical decisions.** Resolve the reproduced Brent and likelihood-tie counterexamples and complete denominator propagation.
5. **Complete replay.** Verify every verdict-bearing provisional field, diagnostic, policy freeze, wire assignment and finalized custody record.
6. **Enforce the full runtime boundary.** Cover launch, replay, teardown and every failure path with independent deadlines and conservative admission measurements.
7. **Establish genuine one-shot authorization.** Bind the trusted approval, registered queue state, experiment-wide consumption record, owned GPU and charge accounting.
8. **Requalify prospectively.** Preserve the submitted package and receipts, issue new digests, retain complete synthetic evidence, and conduct a fresh independent hostile audit.

### Final binding disposition

| Decision | Binding status |
|---|---|
| R48-QUAL2 executable acceptance | **FAIL_BLOCKER** |
| R48-C1 production authorization | **NO-GO** |
| ALOI-CONFIRM unsealing | **PROHIBITED** |
| Queue disposition | Retain `blocked_pending_r48_qual2_xhigh_go` |
| Scientific confirmation | **NOT_RUN** |
| Audit confirmation attempts consumed | **0** |
| Audit GPU charge | **0.0 GPU-min** |

**Preserve the seal. Do not issue a GO approval JSON, acquire the production consumption lock or launch R48-C1 against either audited digest.**