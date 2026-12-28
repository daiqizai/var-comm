# R1-P6 | Channel-dependent verification on CORD-v2

**Phase 4 verdict — FAIL.** Among 97 eligible validation receipts, four changed query with a predicted gain above 0.01 fields. All four had tied optimal queries at zero noise. Channel-aware selection saved just **0.00122 expected fields per receipt** over the fixed selector across the integration range. Equal-cost forward parity had lower predicted risk than interactive verification at every tested crossover. The annotated outcomes give a less certain comparison.

## Gates on held-out documents

The primary score is the exact posterior expectation of the number of wrong fields, conditional on one simulated initial read. The separate annotation score fixes the true receipt and averages over the refinement channel alone. All intervals use 2,000 paired receipt bootstrap resamples with fitted folds fixed.

| Criterion | Soft arithmetic | Hard arithmetic |
|---|---:|---:|
| Consequential switch through e = 0.25, target ≥15% | 4/97 = 4.12% [1.03, 8.25], FAIL | 0/97, FAIL |
| Integrated reduction vs fixed, target ≥5% | 0.248%, FAIL | 0.000%, FAIL |
| 95% interval for reduction strictly positive | [0.005, 0.637]%, PASS | [0, 0]% to rounding, FAIL |
| Joint verdict | FAIL | FAIL |

A switch compares the optimal query at each grid point to the zero-noise optimizer, requiring a different index and a gain strictly above 0.01. Ties within 1e−12 go to the first field. **Zero** consequential switches started from a unique optimum. Only receipt 99 beat every zero-noise maximizer by more than 0.01. Breaking the fixed selector's ties by highest marginal uncertainty shrank the integrated gain to 0.040%. In 20 additional simulated OCR redraws on these same documents, there were 0–8 switches per redraw, 0–1 with a unique initial winner, and median reduction 0.219% (range 0–0.466%). These exploratory repeats do not enter the gates.

## Expected errors per receipt

All six columns use the soft posterior. Fixed selects at zero noise, shuffled selects at a document-specific permutation of the nine crossover values, and aware selects at the actual crossover. Every interactive decoder uses the actual crossover and full joint distribution. Uncertainty queries the least certain marginal. Lower residuals are better.

| e | No query | Uncertainty | Fixed | Shuffled | Aware | Forward FEC | Reduction vs fixed, % [95% CI] |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.63303 | 0.35379 | 0.35234 | 0.37009 | 0.35234 | 0.13606 | 0.000 [0, 0] |
| 0.02 | 0.63303 | 0.37451 | 0.37342 | 0.38152 | 0.37330 | 0.22502 | 0.033 [0, 0.087] |
| 0.05 | 0.63303 | 0.40388 | 0.40311 | 0.41340 | 0.40287 | 0.30888 | 0.061 [0, 0.196] |
| 0.08 | 0.63303 | 0.43253 | 0.43227 | 0.43994 | 0.43173 | 0.37154 | 0.125 [0, 0.363] |
| 0.12 | 0.63303 | 0.46918 | 0.46963 | 0.47867 | 0.46864 | 0.43576 | 0.210 [0, 0.577] |
| 0.16 | 0.63303 | 0.50381 | 0.50498 | 0.50638 | 0.50355 | 0.48562 | 0.284 [0, 0.773] |
| 0.20 | 0.63303 | 0.53539 | 0.53712 | 0.53621 | 0.53539 | 0.52593 | 0.322 [0, 0.841] |
| 0.25 | 0.63303 | 0.56972 | 0.57162 | 0.57050 | 0.56972 | 0.56410 | 0.331 [0.034, 0.763] |
| 0.30 | 0.63303 | 0.59516 | 0.59707 | 0.59698 | 0.59516 | 0.59215 | 0.319 [0.022, 0.745] |
| Integrated | 0.63303 | 0.49226 | 0.49311 | 0.49696 | 0.49188 | 0.46131 | 0.248 [0.005, 0.637] |

Integration uses normalized trapezoids from 0.05 to 0.25 and the percentage difference of integrated receipt means divided by the fixed mean. The following rows separate posterior risk from factual performance.

| Integrated score | No query | Uncertainty | Fixed | Shuffled | Aware | Forward FEC |
|---|---:|---:|---:|---:|---:|---:|
| Soft, annotated truth | 0.53608 | 0.37340 | 0.38578 | 0.37816 | 0.38087 | 0.37246 |
| Hard, posterior | 0.16490 | 0.13106 | 0.13106 | 0.13236 | 0.13106 | 0.12492 |
| Hard, annotated truth | 0.19588 | 0.14114 | 0.14114 | 0.14421 | 0.14114 | 0.13165 |

Against annotations, the soft aware reduction vs fixed was **1.273% [−0.484, 4.033]%**. The FEC-minus-aware difference was −0.03057 [−0.04003, −0.02175] fields under the posterior and −0.00840 [−0.06347, 0.05142] against annotations. The latter interval includes zero. Posterior optimality among the available queries guarantees nonnegative predicted gains over fixed. It provides no such guarantee against annotations.

## Where the query changed

Validation row IDs identify the original receipts. Each row uses the crossover with the largest qualifying posterior gain through 0.25. The final column averages the actual annotated error over both possible responses.

| Receipt | e | Fixed → aware | Posterior residual | Annotation residual |
|---:|---:|---|---:|---:|
| 97 | 0.25 | total → cash | 0.87145 → 0.79170 | 0.50 → 0.25 |
| 21 | 0.25 | menu[0] → menu[3] | 1.38083 → 1.35169 | 1.50 → 1.25 |
| 99 | 0.20 | cash → menu[0] | 1.10616 → 0.99769 | 0.00 → 0.20 |
| 73 | 0.25 | cash → change | 0.57403 → 0.56118 | 0.50 → 1.25 |

Receipt 97 records a 25,000 purchase, 30,000 cash and 5,000 change. The initial joint decoder selected 80,000 cash, so checking cash helped. On receipt 99, cash and change each had noiseless value 0.31773, ahead of the menu price at 0.30847. At e = 0.20 the values became 0, 0.08972 and 0.10847 respectively. The joint decoder already had every field right. A corrupted answer could move the menu price from 39,000 to 39,008.

## Dependency-break audit

A hub participates in the most factors, with ties favoring total then subtotal. Propagation means introducing at least one error on a previously correct **other** field connected to the queried field. The local control updates the same hub alone. The table reports integrated probabilities under the soft decoder. The mismatch subsets overlap the real cohorts. No propagation threshold was specified.

| Population | n | Hub | Uncertainty | Local hub | Aware |
|---|---:|---:|---:|---:|---:|
| All real | 97 | 0.210% | 0.126% | 0% | 0.198% |
| B, no identity within 1% | 1 | 0% | 0% | 0% | 0% |
| Any exact mismatch | 12 | 0% | 0% | 0% | 0% |
| Any mismatch beyond 1% | 9 | 0% | 0% | 0% | 0% |
| Controlled break | 93 | 5.352% | 3.851% | 0% | 3.662% |

- Receipt 55, the sole natural B case, has two 60,000 menu entries and total 60,000. A single document cannot establish safety. Outside the integration range, receipt 91 has menu 39,091 and subtotal 40,000. At e = 0.02 a flipped total reply indicated 44,080 instead of 44,000 and moved correct cash from 50,000 to 50,060 with probability 2%.
- For each A receipt, the generator tried the hub then other fields in order, toggling one truth to its alternative only if the number of violated factors increased. Pairs, graph, reliability and initial error mask stayed fixed. No eligible toggle existed for 49, 67 or 84. On receipt 40, changing total from 379,500 to 329,500 caused a correct noiseless hub reply to move tax from 34,500 to 3,450. At e = 0.20 that harm had probability 80%.
- On the 93 breaks, noiseless hub verification propagated errors in 20/93 cases. Integrated hub risk rose **5.13 percentage points [1.90, 9.02]** against the same unbroken receipts. The hub-minus-uncertainty gap was 1.50 points [−2.77, 5.75]. Integrated truth residuals were 1.2871 for hub, 1.2124 for uncertainty and 1.2408 for local hub. The controlled arm measures susceptibility to these perturbations, without estimating their natural prevalence.

## Protocol and reproducibility

- Only the validation file was opened. The optional train200 file was absent. Of 100 documents, rows 41, 59 and 60 had 17, 13 and 2 parsed fields respectively and were excluded. The other 97 yielded 546 fields. A contains 96 with at least one identity within 1%. Five folds of 20/20/19/19/19 stratified by cohort, exact mismatch and field count below six kept each evaluation document out of its own fit.
- Signed hundredths handle grouped thousands and decimals. Discounts and change use magnitudes, menu credits keep signs, and a percentage-only discount is excluded. The graph uses field presence alone. Its factors check menu sum against either subtotal or total, net subtotal plus tax and service less discount against total, and cash less total against change. Missing adjustments contribute zero. Nine of 214 factors miss by over 1% of the right-hand amount.
- OCR is simulated on real annotations. Each pair includes the truth and one digit substitution or zero shift. Relative word height (543 matches, median fallback), digit count and random blur determine the observed initial reliability. Mean simulated crossover was 0.195 and 115 top choices were wrong. This idealized two-candidate coverage and the OCR error model limit generalization to image OCR.
- The soft potential is exp(−β times the number of violations beyond 1%). Each training fold sets β to the log ratio of passing to failing factors with 0.5 added to both counts (2.963–3.094). The reported log-loss grid is diagnostic only. Hard decoding requires exact equality. With no feasible assignment on 12 real documents it falls back to independent likelihoods. The 85 feasible documents alone also had zero consequential switches. Impossible noiseless replies enforce the observed bit or parity with minimum changes to the initial hard decision.
- The simulation assumes the original transmission establishes shared binary candidate lists and field order. The canonical bit identifies the higher amount. The receiver can invert it to answer whether its top candidate is correct without sending its ranking. The accounting covers incremental traffic only. The query index costs ceil(log₂ M) reliable reverse bits plus one forward BSC bit. Forward FEC sends that many total bits as independent BSC uses carrying XOR parities of the original candidate labels, with fixed distinct non-unit columns ordered by decreasing bit count then increasing integer. Decoding sums over every received parity word using the true crossover. The total was 3/4/5 bits for 29/63/5 documents. No verification spends zero additional bits.
- All binary assignments and response patterns were enumerated. Per-field posterior majority minimizes unweighted error. Maximum normalization and risk recomputation errors were 2.22e−15 and 5.33e−15, respectively. Paired Monte Carlo used ten streams per receipt, common random numbers across policies and 4,096 draws per stream. The largest absolute receipt-mean discrepancy across models, arms, channels and policies was 0.001055 fields, below 0.01. **One draw per seed alone failed** at 0.03828. The CSV retains both estimates.
- Run `run_experiment.py --split validation` using the specified frozen Python. The script sets CPU-only execution and the requested TMPDIR. Phase 5 has a separate output directory and requires both `--split test` and the explicit authorization flag `R1_P6_PHASE5_AUTHORIZED=1`. It was not run. The 3,420 CSV rows index receipt, arm, model and crossover. The cohort column identifies the source receipt and partition distinguishes controlled breaks. Bare policy columns are posterior risks and `_truth` columns use annotated or perturbed truth. The JSON summaries include the ordered grids, bootstrap bounds, selected examples, source and data hashes, and bit checks.
