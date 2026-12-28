**R1-P1 completed. The survival gate failed.** Fine-context constraints produced intermediate gains, while joint-context constraints produced point estimates below the 5% collapse threshold.

| Rate | Fine gain | Joint gain |
|---|---:|---:|
| 4 bits | 12.64% | Over budget |
| 8 bits | 10.74% | 0.18% |
| 16 bits | 13.06% | 1.30% |

No rate achieved ≥20% reduction across three attributes. Joint-gain confidence intervals extend above 5%, so statistical confirmation of collapse remains open.

**Exact boundary:** The controlled experiment verified \(G=(A-V)/(H-V)\) across 126 cells. Residual posterior variance alone cannot determine survival. Equal-variance channels achieved gains of 0% and 47.37%.

**Audit passed.** Both holdouts remained untouched, GPU usage was zero, all 13,176 prediction rows were verified, and independent recomputation differed by at most \(3.73\times10^{-14}\). Two complete runs produced identical files.

The 2-bit fine and 2/4-bit joint policies required additional context bits and are explicitly marked as diagnostics.

### Deliverables

- [REPORT.md](REPORT.md)
- [summary.json](summary.json)
- [sanity_check.json](sanity_check.json)
- [per_doc_results.csv](per_doc_results.csv)
- [run_experiment.py](run_experiment.py)

All files remain inside the isolated experiment directory. No parent repository changes or pushes were made.