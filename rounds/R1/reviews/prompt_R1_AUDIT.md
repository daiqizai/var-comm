# Phase-5 Independent Auditor (`R1-AUDIT`): Log Recomputation, Command/Config Audit & Failure-Case Inspection

You are an INDEPENDENT AUDITOR who did NOT participate in Round 1 proposals or Round 1 Phase-4 experiments.
Worktree: `$SEMCOM_WORKTREE`
Python env (CPU only): `$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python`
Set `TMPDIR=$SEMCOM_CACHE_DIR/tmp`.

STRICT READ-ONLY RULES:
- Do NOT modify any files or run GPU jobs.
- Do NOT open `cord_v2/test_structured.json` or `funsd/test.parquet` (only verify that none of the 4 experiment scripts/logs accessed them!).

YOUR AUDIT MISSION across ALL FOUR Phase-4 experiments:
1. `experiments/R1-P4_cosurvival/`
2. `experiments/R1-P3_prior_evidence/`
3. `experiments/R1-P6_active_verif/`
4. `experiments/R1-P1_rdp_factuality/`

For EACH of the 4 experiments, independently run Python checks on its per-sample CSV (`per_doc_results.csv` / `per_template_results.csv` / `per_receipt_results.csv`), `summary.json`, `sanity_check.json`, `run_experiment.py`, and `REPORT.md`, and report:
1. **Independent Table Recomputation**: Recompute the headline summary numbers directly from the raw per-sample CSV rows using your own independent script and report the exact `max_abs_diff` vs `summary.json` and `REPORT.md`. Flag ANY discrepancy, silent filtering, or denominator mismatch!
2. **Code, Command & Holdout-Lock Audit**: Verify in `run_experiment.py` and `sanity_check.json`:
   - Did ANY Phase-4 run read `cord_v2/test_structured.json`, `funsd/test.parquet`, or `R1-P3 confirm_seeds 10000..10079`?
   - Was any ground-truth / realized-mask / test-label information accidentally leaked into an adaptive policy or calibration fit?
   - Are bit budgets / channel overheads fairly accounted for across all comparators?
   - Are independent source units (documents / templates / receipts) respected in aggregation & bootstrap?
3. **Failure-Case Spot-Check (2–3 concrete samples per experiment)**: Pull actual rows/IDs from the CSVs explaining WHY each hypothesis failed (or where an edge-case signal survived — e.g., `R1-P3` learned MLP +12.18% NLL vs SD1.5 weak signal; `R1-P1` Service/Card vs Discount & equal-variance erasure vs soft-noise law; `R1-P4` FUNSD visual-only ~50% vs layout MDS dominance; `R1-P6` the 4 tied reversals & Receipt 40 counterfactual break!).
4. **Honest Verdict Calibration**: Confirm whether the "0/4 passed Phase-4 gates -> do NOT run Phase-5 holdout confirmation (preserve clean holdouts)" decision is completely warranted, AND identify ANY genuinely valid narrowed scientific claim or bug/artifact (e.g., whether SD1.5's weak evidence in `R1-P3` reflects a genuine SD1.5 ELBO weakness or a benchmark rendering/SNR calibration issue!).

Output a concise, evidence-backed Markdown audit report with exact numbers and file paths.
