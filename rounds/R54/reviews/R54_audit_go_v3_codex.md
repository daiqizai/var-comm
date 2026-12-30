# R54-AUDIT-GO-v3 — Independent pre-unseal final re-audit

**R55 must remain sealed.** All three original statistical counterexamples are resolved. Every explicitly requested hostile regression passed. Independent testing nevertheless identified two additional P0 failure modes and incomplete P1 null validation.

## 1. Disposition

| Finding | Result |
|---|---|
| P0-A — Artifact cross-binding | PASS |
| P0-B — Authorization parser | **BLOCKER** |
| P0-C — Exact statistical adjudication | PASS |
| P0-D — Deadline and one-shot receipt | **BLOCKER** |
| P0-E — Budget reconciliation | PASS |
| P1 — Context-aware null validation | PARTIAL |
| P1 — Full-state documentation | PASS |
| Independent DEV summary replay | PASS |

## 2. Remaining P0 blockers

### P0-B — Markdown code examples can still authorize unsealing

**Evidence** — `eval_confirm_blind.py:106–176`

All 26 targeted invalid report bodies raised `TamperVerificationError`. Both canonical positive controls passed.

However, the following additional counterexample was accepted at the required logical v3 audit path. Append this Python-generated string to the valid four-digest block.

```python
tail = (
    "**REJECTED. Keep sealed.**\n\n"
    "~~~text\n"
    "~~~\u00a0\n"
    "Binding verdict — GO\n"
)
```

The character following the second tilde sequence is a nonbreaking space, U+00A0.

I independently rendered this document using `markdown_it` in CommonMark mode. The affirmative line remains inside the fenced code block. The only visible disposition outside that block explicitly rejects unsealing.

The actual authorization parser returned `verdict="GO"`.

The closing-fence expression at line 137 accepts Unicode whitespace through `\s*`, creating a disagreement with CommonMark fence recognition.

Additional incorrectly accepted cases included:

- An affirmative line enclosed in a multiline Markdown inline-code span.
- An affirmative line enclosed in an HTML `pre` element.
- An additional conflicting digest line containing trailing whitespace.
- A second verdict mention in a fence information string.

The implementation computes `label_mentions` but never enforces its counts.

**Required remediation.** Enforce an unambiguous authorization grammar, reject ambiguous Markdown structures, and enforce exactly one raw occurrence of each required digest label.

### P0-D — Alarm interruption can consume the lock without recording a receipt

**Evidence** — `eval_confirm_blind.py:817–826,922–941`

All three previous defects passed their requested regressions.

| Regression | Verified result |
|---|---|
| D1 — Invalid wall limits | All six exited 2 |
| D2 — 1,501-second preflight | Aborted before lock |
| D2 — 1,501 seconds immediately before open | Aborted before lock |
| D3 — Losing concurrent launcher | Exit 2, winner receipt byte-identical |

A separate interruption window remains between successful exclusive creation and recording receipt ownership.

I reproduced it with an in-memory exclusive-open substitute and deterministic delivery of the actual installed `SIGALRM` handler using Python line tracing.

| Alarm delivered before line | Lock exists | `lock_acquired` | `should_write_receipt` | Receipt written |
|---|---|---|---|---|
| 824 | Yes | False | False | No |
| 825 | Yes | True | False | No |

The reproducing injection, executed after successful synthetic exclusive creation, was:

```python
if (
    frame.f_code is ev.run_blind_evaluation.__code__
    and event == "line"
    and frame.f_lineno == 824
):
    signal.raise_signal(signal.SIGALRM)
```

Repeating with line 825 produced the second failure.

Both executions raised `DeadlineExceededError`. Both left the synthetic one-shot lock consumed without a failure receipt, violating the preregistered P0-13 receipt guarantee.

Ordinary lock-metadata failure and post-loading deadline failure correctly generated failed receipts.

**Required remediation.** Protect exclusive creation and ownership bookkeeping against asynchronous alarm delivery. Restore deadline enforcement immediately afterward while preserving losing-launcher receipt exclusion.

## 3. P0-C — Exact adjudication PASS

Independent integer sign-flip enumeration over all 100,000 registered draws and exact rational bootstrap calculations over all 20,000 draws reproduced the implementation.

| Fixture | Independently verified result | Adjudication |
|---|---|---|
| Bootstrap cancellation | Lower CI `0.0`, `pos_ci95=False` | `INCONCLUSIVE` |
| C1 sign-flip | 3,154 exceedances, `3155/100001` | `CONFIRMED` |
| C2 MME rounding | Exact mean below `1/1000` | `STATISTICALLY_POSITIVE_BELOW_MME` |

The cancellation fixture contained 339 negative and 219 exactly zero bootstrap draws.

The exact C2 mean was:

```text
18446744073709551/18446744073709551616
```

All three requested decision-boundary defects are closed.

## 4. Independent DEV rehearsal replay PASS

I independently reconstructed the primary endpoints, secondary mechanisms, receiver geometry, Holm adjustments and four Markov simulations from the retained utilities and frozen policies.

| Verification | Result |
|---|---:|
| Retained NPZ arrays matching original rehearsal | 101/101 |
| Independently reconstructed midpoint arrays | 80/80 |
| Summary leaf values matched | 591/591 |
| Numeric values matched | 437/437 |
| Fraction fields matched | 96/96 |
| Maximum absolute error | **0.0** |

Historical hardware and timing fields were reconciled against the original rehearsal records.

| DEV endpoint | Mean | Exact Holm-adjusted one-sided p |
|---|---:|---:|
| E1 VGGT-L | +0.002674232 | `2/100001` |
| E2 DINOv2-B | +0.001333790 | `602/100001` |

These results concern DEV rehearsal exclusively.

## 5. P1 — Conditional null validation remains partial

**Evidence** — `bifurc_core.py:102–162`

All previously reported invalid null fixtures now reject correctly. Legitimate zero-valid-draw M2/M3 intervals also pass.

Two additional defects remain.

First, the following invalid primary interval is accepted:

```python
{
    "primary": {
        "ci95": [None, None],
        "valid_boot_draws": 0
    }
}
```

The exception at line 160 lacks an M2/M3 context check.

Second, an invalid observed denominator can coexist with positive valid bootstrap and permutation counts. The current guard incorrectly rejects the resulting legitimate null point estimate.

The reproducing utility fixture was:

```python
u_la = np.ones((100, 8))
u_qg = np.ones((100, 8))
u_la[:, 0] = u_qg[:, 0] = 0
u_la[:50, 1] = -1
```

The evaluator's mechanism calculations produced invalid observed LA roots, 9,238 valid bootstrap draws and 20,000 valid permutation draws. Both M2 and M3 legitimately produced `point=None`, which the validator rejected.

The corrected module docstring and independent enumeration both establish exactly **289 Full states**.

## 6. Artifact integrity and regression suite

All four independently recomputed on-disk SHA-256 values matched the supplied pins.

```text
bundle_file_sha256 = 94ad78f4dccbe27021b44a6f766a06485a13413cc9b464a0aa4a5f1341b47cdb
public_manifest_v2_sha256 = 3a435bc07360bb73aa5e093746f6a0b6293cbbdd0c0c43d87ab16ad4cc15e73d
preregistration_sha256 = c0a04d3fd2e996380dcfbaab902ff150dc2a3fc0bf619c6c5b7cb80d32e61e76
preregistration_amendment_sha256 = e490306c62cf63564e92a85fc9af173d32d64626601d9adb50e397256b249480
```

T1–T5 and T7–T9 passed, including all 13 T5 rejection cases and all seven supplied T9 authorization cases. Filesystem-writing fixtures used in-memory substitutes and isolated CPU child processes.

T6's permitted custody assertions passed. Its directory-listing assertion was deliberately omitted to honor the stricter isolation requirement.

## 7. Cohort custody and resource accounting

| Check | Result |
|---|---:|
| Deterministic target objects | 100 |
| Reserved membership | 100/100 |
| Calibration overlap | 0 |
| Legacy-rank overlap | 0 |
| Reserved extracted-image counter | 0 |
| Reserved decoded-image counter | 0 |
| Target membership digest | MATCH |
| One-shot lock | ABSENT |
| Additional audit GPU-min | **0.0000** |
| Remaining recorded grant | **44.1383 GPU-min** |

The permitted custody evidence supports continued physical non-extraction. No sealed directory, confirmation manifest or real archive was inspected.

All Python testing used the specified isolated interpreter with `-I -B` and `CUDA_VISIBLE_DEVICES=""`. No worktree or cache files were modified. This report is returned in chat under the read-only constraint.

**R55 remains NOT_RUN.** Preserve the frozen artifacts and sealed cohorts pending correction and independent verification of the two remaining P0 failure modes.

Binding verdict — NO-GO