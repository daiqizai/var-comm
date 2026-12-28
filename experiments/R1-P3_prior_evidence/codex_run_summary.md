**Phase 4 completed. Neither SD1.5 mechanism claim passed.**

| Validation gate | Result | Verdict |
|---|---:|---|
| Separate α/β NLL reduction | −0.0174% | FAIL |
| Identifiable α ≠ β | 95% CI includes zero | FAIL |
| Aware sender vs naive | −0.31% | FAIL |
| Aware sender vs temperature | 0.00% | FAIL |
| Moving inverted-U peak | Absent | FAIL |

The learned MLP control achieved **12.18% factual NLL improvement**, but its accuracy peak stayed fixed across channel strengths and disappeared under log-loss. This supports the scoring-rule critique.

SD1.5 recovered very weak evidence despite correctly calibrated channel strengths, limiting broader conclusions.

**Verification:** 67,200 real fp16 UNet evaluations, 2.21 GPU-minutes, 2.34 GiB peak reserved memory, 2,000 bootstrap resamples and exact CSV replay. All 80 confirmation templates remain untouched.

All five mandatory deliverables are saved in the experiment directory. The explicit-bit comparison matches the allocation budget, with physical rate equivalence unverified.

[Report](./REPORT.md) · [Summary](./summary.json) · [Sanity checks](./sanity_check.json) · [CSV](./per_template_results.csv) · [Complete package](./R1-P3_phase4.zip)

No parent repository changes or Git operations were made, respecting the isolation requirement.