**R1-P6 completed. The mechanism failed both pre-registered effect-size gates.**

| Metric | Result | Gate |
|---|---:|---|
| Consequential query reversals | 4/97 (4.12%) | FAIL ≥15% |
| Integrated residual reduction | 0.248% | FAIL ≥5% |
| Bootstrap 95% CI | [0.005%, 0.637%] | PASS >0 |
| Counterfactual hub propagation | 5.35% | Descriptive |

All four reversals began with tied zero-noise optima. Equal-bit forward FEC achieved lower posterior risk at every tested crossover.

Exact Bayesian checks passed. The expanded Monte Carlo check passed with a maximum discrepancy of 0.001055 fields. Ten individual draws alone missed the tolerance.

**All five deliverables are saved locally.**

- [REPORT.md](REPORT.md)
- [run_experiment.py](run_experiment.py)
- [summary.json](summary.json)
- [sanity_check.json](sanity_check.json)
- [per_receipt_results.csv](per_receipt_results.csv)

The experiment used real receipt annotations with simulated OCR ambiguity and five-fold validation. Only one natural Cohort B receipt qualified, limiting conclusions about natural dependency failures.

The test split remained untouched. GPU usage was zero. All writes stayed within the experiment directory.