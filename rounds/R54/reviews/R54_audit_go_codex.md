# R54-AUDIT-GO — Independent pre-unseal forensic audit

**Disposition: R55 must remain sealed pending remediation and re-audit.**

The frozen scientific calculations reproduce exactly. However, independent hostile testing identified authorization, weight-integrity, numerical adjudication, and one-shot execution defects that prevent approval of an irreversible confirmation run.

## 1. Verified artifact identities

```text
bundle_file_sha256 = 94ad78f4dccbe27021b44a6f766a06485a13413cc9b464a0aa4a5f1341b47cdb
preregistration_sha256 = c0a04d3fd2e996380dcfbaab902ff150dc2a3fc0bf619c6c5b7cb80d32e61e76
public_manifest_sha256 = 67d82f1bdc419ee34e5ecde647cace4dd8d3b93267babd38639e1081fd7ea152
bundle_content_sha256 = d584961d131b97935aca413eba77dcd919ae3eaf327058dc0fa954d52a4229d4
```

All four independently computed checkpoint hashes match both the current bundle and public manifest.

| Checkpoint | Verified SHA-256 |
|---|---|
| DINOv2-B LearnedAttn | `9b53b62293688a23d2ba08a7736267ab2e0d2d441ab77c417d7e092195b0936f` |
| DINOv2-B QualityGate | `079cd9f604542b57012eeb7c7d88fde1ac2e15c9fb8df157b61a501d0ceabdc0` |
| VGGT-L LearnedAttn | `d8f6c3bbb697a410790c345965147afb4766f2738c0d504cc7961389ed0c8e61` |
| VGGT-L QualityGate | `cee225c40f723a1faf12257c314dfdca41e1165efd3a464daca3f57e02a9300a` |

Both backbone weight files and both DINOv2-B configuration files independently passed SHA-256 verification. All four head checkpoints loaded on CPU with finite parameters and the registered training metadata.

## 2. Isolation and cohort governance — PASS

| Independent check | Result |
|---|---:|
| Deterministically ranked candidate objects | 100 |
| Overlap with registered CALIB | 0 |
| Overlap with legacy ranks 101–200 | 0 |
| Membership in reserved set | 100/100 |
| Reserved objects matching ranks 201–1000 | 800/800 |
| Reserved extracted / decoded counters | 0 / 0 |
| Extraction parent entries | Exactly `ALOI_CALIB`, `ALOI_CONFIRM` |
| R55 one-shot lock | Absent |

The independently generated ordered cohort digest is `6b486fec136efc98e989eea76a9864502b2f598f51105ddb611fb0d9a92c3acb`.

The available custody evidence supports physical non-extraction. The archive's filesystem size matches `1,913,379,328` bytes. I did not open the archive, inspect the sealed directory or manifest, or decode confirmation images.

## 3. Independent numerical reconstruction — PASS

I reconstructed the likelihood distributions independently using polynomial aggregation for Six and four arrival-count multiplicities for Full and D.

| Statistic | Distinct states | Independently computed TV |
|---|---:|---:|
| Full | 289 | 0.8146427884534628 |
| Six | 194,769 | 0.5633930561228133 |
| D | 33 | 0.7941664966466960 |

All **100 frozen policies**, comprising **19,509,100 bitmap positions**, matched independent exact-rational decisions. The corresponding rates, static actions, oracle actions, hashes and manifest entries matched.

The supplied T1–T4 and T6 tests passed. Additional hostile testing established:

- 180 exact centered-gain identities and 540 off-midpoint triangle identities passed.
- Positive, negative and collapsed curvature cases passed.
- Rational inputs `1/3`, `1/9`, `1/33`, and `1 ± 2⁻⁶⁰` passed through the actual policy freezer.
- The binary64 tie and its adjacent representable weights returned the correct AAA, AAA and AAB decisions.
- The R49 Gate-C reversal reproduced at `−0.0030859871109032` versus `+0.0030859871109032`. Reconsuming the serialized frozen policy produced exactly zero drift.

### Complete DEV rehearsal replay

I independently regenerated all five CSVs, including percentile bootstraps, sign-flip tests, paired label permutations, Holm adjustments, BSC corruption and four causal Markov simulations.

| Artifact | Rows | Compared fields | max_abs_err |
|---|---:|---:|---:|
| `table_a_common_weight.csv` | 20 | 880 | `0.000e+00` |
| `table_b_dev_midpoint.csv` | 10 | 440 | `0.000e+00` |
| `common_weight_grid.csv` | 90 | 3,960 | `0.000e+00` |
| `bsc_feedback_sensitivity.csv` | 50 | 400 | `0.000e+00` |
| `markov_drift_sensitivity.csv` | 120 | 720 | `0.000e+00` |
| **Total** | **290** | **6,400** | **`0.000e+00`** |

All 5,442 numeric CSV fields and all associated categorical and null fields matched.

The 20 DEV utility/accuracy arrays matched byte-for-byte. All 80 saved midpoint-policy arrays reproduced with zero error. The scientific summary metrics and DEV predictions also matched exactly. Hardware and extraction timing metadata were reconciled against the retained receipts where available.

### Primary Holm-2 endpoints

These are **DEV rehearsal results only**.

| Endpoint | Estimate | 95% bootstrap CI | Holm-adjusted one-sided p |
|---|---:|---|---:|
| E1 VGGT-L | +0.002674232 | [0.001942663, 0.003445711] | 0.0000199998 |
| E2 DINOv2-B | +0.001333790 | [0.000316380, 0.002363171] | 0.006019940 |

### Secondary Holm-4 endpoints

| Endpoint | VGGT-L estimate | Adjusted p | DINOv2-B estimate | Adjusted p |
|---|---:|---:|---:|---:|
| M1 ΔK | +0.681198 | 0.000040 | +0.339752 | 0.004900 |
| M2 Δwidth | +0.028551 | 0.000150 | +0.028030 | 0.000200 |
| M3 Δmidpoint | −0.119269 | 0.000150 | −0.119345 | 0.000200 |
| M4 Δ(Full−Static) | +0.008671 | 0.001430 | +0.004325 | 0.243488 |

Valid ratio-bootstrap draws were 19,982/20,000 for VGGT-L and 20,000/20,000 for DINOv2-B. Both permutation families had 20,000 valid draws.

## 4. Code inspection and tamper testing

The evaluator contains no calls to `fit_beta_bounded_brentq_cpu` or `freeze_exact_policy_entry`. It consumes frozen betas, SR routes and serialized policies. All 30 frozen betas are interior, with maximum `167.5155551904966`.

The COIL training masks, seeds, optimizer settings, architecture and DEV calibration separation match the registration. R51 preprocessing parity is preserved, including padding, bicubic resizing, L2 degradation, antialiasing and center cropping. The R46 degradation kernel matches, although R46's historical seed derivation differs from R51's.

I exercised the actual evaluator CLI logic using CPU child processes and in-memory file substitutions because the filesystem is read-only. The supplied seven T5 cases passed.

| Additional hostile mutation | Observed result |
|---|---|
| Full, Six or D bitmap bit flip | Exit 2 |
| Static or oracle bit flip | Exit 2 |
| Bitmap mutation with recomputed outer hashes | Exit 2 |
| Individual mutation of each `.pt` file | Exit 2 |
| Forged audit at wrong path | Exit 2 |
| Exact conflicting verdict lines | Exit 2 |
| Missing required digest | Exit 2 |
| Modified weight plus corresponding manifest digest | **Preflight accepted** |
| Empty manifest head-weight dictionary | **Preflight accepted** |
| Ambiguous audit containing a negative verdict sentence | **Preflight accepted** |
| One-bit public manifest seed mutation | **Preflight accepted** |
| One-bit bundle corruption producing malformed JSON | Exit 1 |

Accepted hostile cases were deliberately stopped at the CUDA availability check, before device initialization, lock creation or image access.

## 5. P0 blockers

### P0-A — An approved bundle does not bind the weights actually loaded

**Evidence:** `bifurc_core.py:499–565`, `eval_confirm_blind.py:313–331,398–403`.

The verifier iterates over `manifest["head_weights_sha256"]` without requiring equality with the authenticated bundle's weight mapping.

**Reproduced counterexample**

1. Flip bit zero at byte offset `2109460` in `VGGT_DINOv2_L_LearnedAttn_COIL.pt`.
2. Update only its public manifest weight digest.
3. Leave the approved bundle, bundle digest and preregistration digest unchanged.

The modified checkpoint loads successfully and changes one `ln2.bias` parameter. Its new digest is:

```text
add971db5387e371ecccbd8070e4dd698912ef4801098689ef51f564ecaf6b64
```

Preflight accepted it. An empty public head-weight dictionary also passed.

**Required remediation:** Require the exact four expected filenames, sizes and hashes against the authenticated bundle. Require equality of bundle and manifest backbone/head mappings. Bind the public manifest itself to an independently approved digest and recompute the actual preregistration file hash.

### P0-B — The audit authorization parser accepts contradictory evidence

**Evidence:** `eval_confirm_blind.py:76–96`.

The parser accepts alternative verdict punctuation, merely searches the text for digest substrings, and does not reject every contradictory verdict.

The following in-memory audit content passed at the required logical path when followed by the two correct digests:

```text
Binding verdict — GO
Binding verdict — NO-GO. Do not unseal.
```

A fenced example containing an affirmative verdict also passed. An alternative colon-form verdict with both digests embedded in unrelated longer strings passed as well.

**Required remediation:** Require one exact standalone affirmative verdict outside examples, reject conflicting negative verdicts, and parse uniquely labeled 64-hex digest fields against independently pinned values. Bind the reviewed audit artifact to the verified publication revision.

### P0-C — Floating-point bootstrap cancellation can change a primary verdict

**Evidence:** `bifurc_core.py:681–687,711–713,768–778`.

This is a reproducible scientific adjudication error.

```python
d1 = np.array([0.006] * 60 + [-0.006] * 40)
d2 = np.full(100, 0.001)
```

Using the registered seeds, 20,000 bootstrap draws, 100,000 permutations and Holm-2 adjustment produces:

| Quantity | Result |
|---|---:|
| E1 mean | 0.0012 |
| E1 Holm-adjusted p | 0.02803971960280397 |
| Computed CI lower | `2.168404344971009e-19` |
| Exact CI lower | `0` |
| Current adjudication | `CONFIRMED` |

There are 339 bootstrap draws with fewer than 50 positive observations and 219 with exactly 50. Both order statistics defining the lower percentile are exact zero ties.

The current floating-point bootstrap incorrectly satisfies the strict `CI lower > 0` condition.

**Required remediation:** Use integer bootstrap multiplicities and reliable exact or compensated boundary evaluation for decision-critical comparisons. Add this fixture as a regression test. Explicitly preregister the fallback classification when significance is achieved but the CI positivity requirement fails.

### P0-D — One-shot execution can consume the attempt before archive validation

**Evidence:** `eval_confirm_blind.py:135–150,345–373,739–753`.

The atomic `O_CREAT | O_EXCL` lock is correctly inside `try..finally` and follows bundle, backbone and audit checks. Archive existence, byte length, SHA-256 and reserved-cohort validation occur **after** acquisition.

Synthetic execution reproduced three failure modes:

| Failure | Observed outcome |
|---|---|
| Missing archive | Attempt consumed before discovering the missing file |
| Lock-record write failure | Exclusive lock created, receipt reports `lock_acquired=false` |
| Duplicate launch using the same output directory | Prior successful receipt overwritten with `FAILED` |

The evaluator also lacks an enforceable 25-minute deadline.

**Required remediation:** Complete archive integrity and cohort metadata preflight before consuming the attempt. Set lock ownership immediately after successful exclusive creation. Preserve prior receipts against rejected retries, ensure failure accounting, and enforce the registered run cap through the launcher or evaluator.

### P0-E — The signed preregistration's budget gate is unsatisfied

**Evidence:** `R54_PREREGISTRATION_BIFURC_CONFIRM.md:160–165`, especially line 163.

Section 7 requires **total R54 GPU spend ≤10.0 GPU-min and remaining balance ≥45.0 GPU-min**. The actual figures are 15.8617 and 44.1383 respectively.

The queue's rehearsal-only interpretation is consistent with the intended authorization and the document's introductory quota description. The binding six-gate section nevertheless contradicts it.

**Required remediation:** Record a transparent, pre-unseal correction distinguishing the rehearsal cap from total DEV spending, preserve the original preregistration and costs, then update and independently verify the revised digest chain. No scientific endpoint changes or retraining are needed.

## 6. R49 closure table and advisory findings

All 19 historical PASS/FAIL labels match the original R49 audit. Several R54 closure claims overstate the evidence.

| R49 items | Independent disposition |
|---|---|
| 01, 02, 05, 06, 07, 10, 17, 18 | Substantively verified for the submitted artifacts. Weight-binding weakness remains under P0-A. |
| 03, 04, 09 | Simplified-scope retirement is justified. |
| 08 | Partial. Complex/object nonfinites are rejected, but unrestricted `None` remains accepted. |
| 11 | Mathematical checks pass, including independently added collapsed and slope-boundary fixtures. |
| 12 | Reopened by P0-A and P0-C. |
| 13 | Reopened by P0-D. |
| 14 | Reopened by P0-B. Legacy GPU exclusivity remains outside this audit. |
| 15 | Rehearsal replay passes. Receipt preservation remains incomplete. |
| 16 | Existing tests pass, but the newly reproduced hostile cases are uncovered. |
| 19 | No module-level protected-data access identified. The archive argument has a default path despite the table's explicit-flag claim. |

**P1 — Skipped calibration duplicate detection.** Synthetic archive tests verified byte/hash rejection, symlink and hardlink rejection, traversal rejection, PNG mode/size validation and gallery/evaluation completeness. Replacing calibration `vi=4` with another `vi=1` still passed with 2,400 skipped views. Track all 7,200 target member identities, including skipped calibration members.

**P1 — Statistical reporting.** Explicitly flag M2/M3 validity below 95% and document the exchangeability assumptions of the paired tests. The two backbones use the same physical objects, so replication is cross-backbone evidence on a shared cohort.

**P1 — Scientific scope.** The nearly equal final recognition premise holds approximately for DINOv2-B. VGGT-L rehearsal Acc3 is 18.25% versus 5.75%. Restrict any equal-performance interpretation accordingly.

**P2 — Documentation and feedback accounting.** Correct the Full bitmap description from 2,931 to 289 states. Six omits the explicit triple-count statistic but retains discriminatory information. The CSV feedback columns report break-even utility per bit, while the registration additionally promises net charged utility.

## 7. Quota and publication readiness

| Accounting item | Verified GPU-min |
|---|---:|
| Prior rolling window | 359.9268 / 360.0000 |
| Single supplementary grant | 60.0000 |
| DEV freeze | 12.4599 |
| Rehearsal | 3.4018 |
| Total supplementary expenditure | 15.8617 |
| **Remaining** | **44.1383** |
| R55 single-run cap | 25.0000 |

The available balance comfortably covers the predicted 3.5–5 GPU-minute run. Recorded rehearsal peak allocation is 2.372 GiB. These are historical measurements and a forecast, with no guarantee of future runtime.

The R54 public artifacts remain untracked in the inspected worktree. Remote publication and SHA verification therefore remain pending.

## 8. Binding disposition

**Five P0 findings remain open.** Preserve the frozen scientific artifacts and both sealed cohorts. Correct the identified defects, repeat the CPU hostile tests, reconcile the protocol wording and obtain a fresh independent pre-unseal audit before proceeding.

This audit consumed **0.0 GPU-min**. No worktree or cache files were modified. The audit is delivered here under the requested read-only isolation. R55 remains **NOT_RUN**, and its one-shot lock remains absent.

Binding verdict — NO-GO