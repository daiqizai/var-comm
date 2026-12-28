# R3-P1 independent replay and log-loss sensitivity

This supplement preserves the original [dev lock](dev_lock.json) and [report](REPORT.md). The result remains **KILL**. No family met the agreement and Brier cutoffs together at any tested p or resolution. The decision therefore does not depend on the log-score convention, multiplicity procedure, or definition of independent families.

## Point estimates at p = 0.75

All CLINC150 cases with strictly positive held-out differences in agreement, Brier and log loss are shown below. All three use the masked specialist. Classification error was unchanged in each case. None of their three Holm step-down intervals excluded zero.

| Bins | Target | Δagreement | ΔBrier | Δbits | Holm p for agreement | Holm p for Brier | Holm p for bits |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 | group09 | +0.0002063741 | +0.0000115987 | +0.0000160044 | 0.187906 | 1.000000 | 0.914543 |
| 2 | in_scope | +0.0000040939 | +0.0000006465 | +0.0000174668 | 0.187906 | 0.729635 | 0.819590 |
| 4 | in_scope | +0.0000089165 | +0.0000056355 | +0.0001285112 | 1.000000 | 0.431784 | 0.671664 |

Only in_scope with the specialist has all three positive differences under the exact pooled empirical law at both resolutions. The group09 binary result illustrates the distinction between fitted-fold predictions on unseen utterances and the population identities for a single empirical law. Large relative recovery on tiny differences cannot establish G3.

## Logarithmic score at the boundary

The locked cross-fit protocol clips probabilities to [10⁻¹², 1−10⁻¹²] for log scoring. A fitted conditional can put zero mass on a label that occurs in a held-out fold. In that case even one possible rendered output with zero probability on the true source label makes the exact expected log loss infinite. [Unclipped scores](unclipped_log_audit.csv) enumerate every family and p using direct transition matrices and extended-real logarithms. Each zero count is the number of source rows with a positive probability of that event.

| Resolution | Infinite Weak | Infinite Strong | Infinite Weak + tag | Infinite Strong + tag |
|---|---:|---:|---:|---:|
| 2 bins | 0/36 | 3/36 | 6/36 | 7/36 |
| 4 bins | 0/36 | 8/36 | 14/36 | 20/36 |

These counts apply separately at each p. Every infinite untagged Strong case used the redundant view and improved Brier at the primary p. All sign-only inversions in the table above have finite unclipped scores. No speech score was infinite. The bootstrap and Holm results use the frozen finite scoring convention. An infinite loss has no ordinary finite bootstrap interval and differences of two infinities are undefined.

## Speech interpretation

At p = 0.75, 0/4 binary and 2/4 quartile speech targets had three positive held-out differences. For quartiles, the Brier changes were +0.0014395825 for digits below five and +0.0042212470 for digits 6–9. Their 95% speaker-resampling intervals were [−0.007269, +0.012160] and [−0.015326, +0.024466]. Both had positive pooled alignment and improved pooled-law Brier. These held-speaker results do not establish the negative-alignment mechanism. The four speakers limit inference.

## Replay

The independent CSV replay checks all lock hashes, reconstructs each text training table, scores explicit transition matrices and pushes resampled source counts through the renderer. It matched 717,600 unit rows, 240 summaries and 864 Holm tests. Maximum absolute score discrepancy was 8.71 × 10⁻¹⁴ or less. Maximum interval discrepancy was below 4.80 × 10⁻¹⁶. See [verification.json](verification.json).

For speech, [speech_partitions.csv](speech_partitions.csv) records each fold's actual quantized predictions for all four speakers. Filter fit=True to reconstruct each training table, or fit=False to recover the corresponding held-out rows. The frozen-model replay verified 32 tables, 16,000 held predictions before crossing with p, and 96 speaker intervals. Its input audit recorded 2,000 verified dev WAV reads, one dev manifest and zero holdout opens.

Run the following from this directory. The first command requires only local artifacts. The second reuses the allowed dev speech manifest and its WAVs.

```bash
export CUDA_VISIBLE_DEVICES=""
py=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$py" -B verify_results.py
"$py" -B verify_speech.py
```
