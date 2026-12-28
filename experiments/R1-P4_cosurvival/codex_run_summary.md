**R1-P4 completed. No tested rate passed all three pre-registered gates.**

| Benchmark | Adaptive wins over MDS | MDS wins over adaptive |
|---|---|---|
| FUNSD visual-only | 4 bits | 8–64 bits |
| FUNSD visual + layout | None | All tested rates |
| CORD | 6, 12 bits | 4, 8, 16, 24, 32 bits |

These comparisons use expected correct pairs divided by two. All three adaptive wins were below 0.18 percentage points, with 95% confidence intervals including zero.

**Mechanism verdict:** The evidence favors a substantial geometry contribution (H2). Semantic complementarity (H1) remains unconfirmed. At 64 bits, FUNSD with layout achieved 60.79% recovery for adaptive placement versus **73.71% for MDS**.

### Deliverables

- [REPORT.md](./REPORT.md) — complete results, crossover analysis and limitations
- [summary.json](./summary.json) — metrics, 2,000-resample bootstrap intervals and gates
- [per_doc_results.csv](./per_doc_results.csv) — 47,544 rows
- [sanity_check.json](./sanity_check.json) — all engineering checks passed
- [run_experiment.py](./run_experiment.py) — reproducible experiment runner

Both holdouts remained untouched. Two independent feature extractions reproduced identical results. Combined GPU extraction took 44.35 seconds, with 828 MiB peak reserved VRAM.

All artifacts remain inside the required experiment directory. No parent files or Git metadata were modified.