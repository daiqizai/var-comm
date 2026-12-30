# R54-AUDIT-GO-v2 — Independent pre-unseal re-audit

**R55 must remain sealed.** The remediation successfully corrects the original bootstrap cancellation, artifact cross-binding, and budget reconciliation. Independent hostile testing nevertheless identified remaining authorization, statistical adjudication, and one-shot execution blockers.

## 1. Disposition

| Finding | Result |
|---|---|
| P0-A — Artifact cross-binding | PASS |
| P0-B — Authorization parser | **BLOCKER** |
| P0-C — Exact bootstrap and adjudication | **BLOCKER** |
| P0-D — One-shot execution and deadline | **BLOCKER** |
| P0-E — Budget reconciliation | PASS |
| P1 — Duplicate skipped views | PASS |
| P1 — Conditional null validation | PARTIAL |
| P1 — Statistical reporting and scope | PASS |
| P2 — Feedback accounting | PASS |

## 2. Remaining P0 blockers

### P0-B — Fenced examples can authorize unsealing

**Evidence:** `eval_confirm_blind.py:80–159`

All 23 requested and related invalid authorization cases rejected correctly. The canonical synthetic authorization passed at the required logical path.

However, `_strip_fenced_code_blocks` toggles its state whenever a stripped line starts with three backticks. It does not correctly handle fence lengths or tilde fences.

**Reproduced counterexample.** Append the following Markdown to a valid four-digest block at the required audit path.

~~~~~text
````text
```
Binding verdict — GO
````
Binding verdict — NO-GO. Do not unseal.
~~~~~

The affirmative verdict is inside the four-backtick example. The negative verdict is outside it.

The actual parser stripped this to the affirmative verdict alone and returned authorization successfully.

Additional incorrectly accepted cases included tilde-fenced examples, indented code, HTML comments, unmatched bold delimiters, and repeated identical digest labels.

**Required remediation.** Parse an unambiguous authorization format, reject malformed or ambiguous structures, and enforce exactly one occurrence of every required digest label.

### P0-C — Two additional primary adjudication boundary failures

**Evidence:** `bifurc_core.py:867–897,934–946`

The original counterexample is fixed.

| Original regression metric | Verified result |
|---|---:|
| Bootstrap draws below zero | 339 |
| Bootstrap draws exactly zero | 219 |
| E1 CI lower | `0.0` |
| `pos_ci95` | `False` |
| Holm-adjusted p | `0.02803971960280397` |
| Adjudication | `INCONCLUSIVE` |

All **44 quantile bounds across 11 adversarial vectors** matched independent exact `Fraction` calculations, including tiny scales, negative ties and adjacent binary64 values.

Two other decision-critical comparisons remain vulnerable.

#### C1. Sign-flip tolerance changes the primary verdict

Using the registered seeds, draw counts, Holm-2 adjustment and E1 MME:

```python
d1 = np.r_[np.full(4, 1/32), 2.0**-46, np.zeros(95)]
d2 = np.full(100, 0.001)
```

The exact one-sided exceedance condition requires all five nonzero observations to retain positive signs. The evaluator's absolute `1e-15` tolerance also counts draws that flip the fifth observation.

| Metric | Evaluator | Exact comparison |
|---|---:|---:|
| Exceedances | 6,230 | 3,154 |
| Holm-adjusted p | 0.0623093769 | 0.0315496845 |
| CI lower | 0.0003125 | 0.0003125 |
| Adjudication | INCONCLUSIVE | CONFIRMED |

The fifth observation changes the mean by only `2.842170943040401e-16` when flipped. The fixed tolerance therefore changes the registered significance decision.

#### C2. Rounding the mean changes the MME classification

```python
d1 = np.r_[
    np.repeat(0.001, 75),
    np.repeat(np.nextafter(0.001, 0.0), 25)
]
d2 = np.full(100, 0.001)
```

The exact E1 mean is

```text
18446744073709551 / 18446744073709551616
```

It falls below the binary64 MME by exactly `2^-64`, and below the registered decimal MME by approximately `3.33934e-20`.

The evaluator converts the exact mean back to binary64 before adjudication, producing `0.001`.

| Metric | Result |
|---|---|
| Holm-adjusted p | `0.000019999800002` |
| Positive CI | `True` |
| Evaluator classification | `CONFIRMED` |
| Exact classification | `STATISTICALLY_POSITIVE_BELOW_MME` |

**Required remediation.** Preserve exact comparisons for sign-flip exceedances and MME adjudication. Restrict floating-point conversion to reporting. Add both fixtures to the regression suite.

### P0-D — Deadline override and completed-receipt race

**Evidence:** `eval_confirm_blind.py:700–708,751–790,873–890,904`

The following synthetic preflight cases passed.

| Case | Exit | Lock acquired | Completed receipt preserved |
|---|---:|---|---|
| Missing archive argument | 2 | No | Yes |
| Missing archive | 2 | No | Yes |
| Wrong archive size | 2 | No | Yes |
| Wrong archive SHA-256 | 2 | No | Yes |
| Calibration overlap | 2 | No | Yes |
| Missing reserved membership | 2 | No | Yes |
| Existing completed output | 2 | No | Yes |

Exclusive creation correctly uses `O_CREAT | O_EXCL`. Simulated lock-record failure produced a failed receipt with `lock_acquired=true`. The default alarm and stage checks also triggered correctly under ordinary synthetic conditions.

Three defects remain.

**D1. The 25-minute cap is overridable.** Supplying `--max-wall-seconds 3600` installed a 3,600-second alarm. With a simulated elapsed time of 1,501 seconds, execution reached the embedding stage. The receipt recorded `max_wall_seconds=3600.0`.

**D2. The alarm starts late.** Preflight occurs before alarm installation. A simulated 1,501-second preflight still reached exclusive lock acquisition and data loading before the first elapsed-time check rejected execution.

**D3. A losing concurrent launcher can overwrite a successful receipt.** The following interleaving reproduced the failure.

1. Launcher B observes no completed receipt and passes the initial lock-existence check.
2. Launcher A acquires the exclusive lock and completes successfully.
3. Launcher B attempts exclusive creation and receives `FileExistsError`.
4. Launcher B enters `finally` and overwrites A's completed receipt with `FAILED`, `lock_acquired=false`.

The synthetic return code was 2. The completed receipt was lost.

**Required remediation.** Enforce a non-increasable 1,500-second limit measured from evaluation start, check the remaining deadline before acquiring the lock, and prevent any losing launcher from writing the winning attempt's receipt.

## 3. Artifact integrity — PASS

All four supplied target SHA-256 digests matched independently computed on-disk values.

The original preregistration, v1 manifest, frozen bundle and four head checkpoints matched the original audit's hashes byte-for-byte. Both backbone weights and both DINOv2-B configuration files also passed independent size and digest verification.

The v2 manifest changes are confined to the schema version, predecessor-manifest digest and amendment digest.

All **26 independent hostile integrity mutations** exited with code 2. This included the original VGGT-L weight mutation at byte offset `2109460`, its updated manifest digest, empty weight mappings, seed mutation, malformed JSON, invalid UTF-8, changes to either protocol document, and rehashed bitmap mutations.

All four heads loaded on CPU with finite parameters.

Independent reconstruction also verified all **100 policies and 19,509,100 bitmap positions**.

| Statistic | States | TV |
|---|---:|---:|
| Full | 289 | 0.8146427884534628 |
| Six | 194,769 | 0.5633930561228133 |
| D | 33 | 0.7941664966466960 |

## 4. Independent DEV rehearsal replay — PASS

I independently reconstructed the scientific calculations from the saved utility arrays and frozen policies, including exact integer bootstrap sums, sign-flip tests, paired label permutations, Holm adjustments, feedback corruption and four causal Markov simulations.

| Artifact | Rows | Fields | Maximum absolute error |
|---|---:|---:|---:|
| `table_a_common_weight.csv` | 20 | 940 | 0.0 |
| `table_b_dev_midpoint.csv` | 10 | 470 | 0.0 |
| `common_weight_grid.csv` | 90 | 4,230 | 0.0 |
| `bsc_feedback_sensitivity.csv` | 50 | 400 | 0.0 |
| `markov_drift_sensitivity.csv` | 120 | 720 | 0.0 |
| **Total** | **290** | **6,760** | **0.0** |

All 5,802 numeric CSV fields and associated categorical and null fields matched.

All **555 summary values** matched. Historical hardware and timing metadata were reconciled against the retained records. All 101 NPZ arrays matched the original rehearsal, and all 20 DEV utility/accuracy arrays matched their retained counterparts.

### Primary endpoints

These results concern DEV rehearsal exclusively.

| Endpoint | Estimate | 95% CI | Holm-adjusted p |
|---|---:|---:|---:|
| E1 VGGT-L | +0.002674232 | [0.001942663, 0.003445711] | 0.0000199998 |
| E2 DINOv2-B | +0.001333790 | [0.000316380, 0.002363171] | 0.006019940 |

The new statistical validity flags reproduced correctly.

| Backbone | Valid bootstrap draws | M2/M3 `valid_ge_95pct` |
|---|---:|---|
| VGGT-L | 19,982 / 20,000 | True |
| DINOv2-B | 20,000 / 20,000 | True |

The three new net charged utility columns also reproduced exactly.

## 5. P1/P2 and regression suite

**T1 through T8 passed**, including all 13 supplied T5 cases. Filesystem-writing tests were exercised with in-memory substitutes and isolated CPU child processes.

An additional synthetic archive containing 7,200 member identities, with skipped calibration view `vi=1` repeated in place of `vi=4`, correctly triggered duplicate rejection before image decoding.

The null-schema remediation remains partial. Unwhitelisted `primary.mean=None` correctly failed. However, `assert_all_finite_tree` still accepted:

```python
{"primary": {"point": None}}
{"full_minus_static": 0.1, "d_retention": None}
{"u1": 1.0, "g2": None}
```

It also rejected the potentially legitimate zero-valid-draw M2 case containing `ci95=[None, None]`.

The amendment promises conditional validation. The implementation currently checks leaf names without validating the associated denominator or context.

The amendment correctly qualifies shared-cohort replication, exchangeability assumptions, and the DINOv2-B-specific near-equal recognition premise. Its corrected Full state count is verified, although the `bifurc_core.py` module header still contains the obsolete `2,931` figure.

## 6. Budget reconciliation and isolation

| Accounting item | GPU-min |
|---|---:|
| Supplementary grant | 60.0000 |
| Historical DEV freeze | 12.4599 |
| Historical rehearsal | 3.4018 |
| Total recorded expenditure | 15.8617 |
| **Remaining balance** | **44.1383** |
| This independent re-audit | **0.0000** |

The amended rehearsal and remaining-balance gates both pass. The retained evidence is consistent with zero additional remediation GPU expenditure.

### Cohort custody

| Check | Result |
|---|---:|
| Deterministic target objects | 100 |
| Calibration overlap | 0 |
| Legacy-rank overlap | 0 |
| Reserved membership | 100/100 |
| Reserved extracted-image counter | 0 |
| Reserved decoded-image counter | 0 |
| One-shot lock | Absent |

The permitted custody evidence supports zero extraction. I did not inspect the sealed directory or its manifest, open the real archive, or decode confirmation images.

All testing used the specified isolated Python interpreter with `-I -B` and `CUDA_VISIBLE_DEVICES=""`. No worktree or cache files were modified. The R54 public artifacts remain untracked locally, so the separate publication gate remains pending.

## 7. Binding disposition

**Three P0 categories remain open.** Preserve the frozen artifacts and sealed cohorts. Correct the parser, decision-boundary comparisons, deadline enforcement and receipt race before another independent CPU re-audit.

R55 remains **NOT_RUN**. Its one-shot lock remains absent.

Binding verdict — NO-GO