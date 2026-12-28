## Reproduction and audit

Use the experiment directory and CPU only. The delivered lock was assembled from separately fitted calibration artifacts. The following commands replay the scored run and verify it.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$py" -u run_experiment.py --mode dev --reuse-lock
"$py" verify_results.py > verification.json
```

For a fresh run with no existing lock, `"$py" run_experiment.py --mode dev` fits, freezes and scores in sequence. A second fit over an existing lock is refused. The open-file audit records the three dev JSON hashes and 2,000 speaker-validated WAV opens with per-file SHA-256 checks. Confirmation requires explicit `--mode confirm --confirm-seal` with the SHA-256 of the lock, intact frozen files and runtime, and all gates passed. It reserves a separate single-use directory before opening any confirmation data. The dev guard check with the correct hash refused on the failed gate.

The CSV contains the exact expected verification probability, final error probability and total risk per unit and condition. For OOS, error is unweighted and risk uses the true-class error cost. The V column always identifies the real model, even on oracle rows. Join matched comparisons by task, unit and code, keeping verifier type fixed. `summary.json` lists state order and metric order. `sanity_check.json` stores correlations in L, X, V order. `frozen/actions.json` includes all decisions and fractional verification probabilities, with axes in the lock. Use the fold named for the evaluation speaker, and the balanced table for masked_fixed. `blind_budget_curve.csv` gives every calibration frontier vertex. Linear interpolation amounts to randomizing within the boundary group. `verify_results.py` replays all unit expectations from words and JSON, checks the two Bayes optima, budget matching, split separation, aggregate scores, TOST intervals and hashes.
