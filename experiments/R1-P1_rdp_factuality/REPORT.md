# R1-P1 · Factual allocation under contextual realism · development

**Survival gate FAIL.** A pass requires at least three attributes at the same rate with ≥20% less error than posterior sampling (PS) and no increase in weighted fine-context TV. The table counts <5% separately, including negative gains. The protocol specifies no cross-attribute collapse rule. Macro values give each attribute equal weight.

| Base bits | Fine bits | Pass count | Below 5% | Mean gain % [paired 95% CI] |
|---:|---:|---:|---:|---:|
| 2 | 4* | 2 | 2 | 15.93 [8.5, 23.3] |
| 4 | 4 | 2 | 2 | 12.64 [6.1, 19.6] |
| 8 | 8 | 1 | 2 | 10.74 [1.6, 19.9] |
| 16 | 16 | 1 | 1 | 13.06 [2.2, 24.4] |

**Mixed result.** No in-budget rate clears the survival gate or has mean gain below 5%. Service clears 20% at 4, 8 and 16 bits. Card clears it only at 4 in budget. Discount gets worse at every rate. Requiring every fine stratum to avoid degradation also fails. These are development point decisions. The intervals allow substantial sampling uncertainty.

With **joint quotas**, the mean reductions are 0.18% [-10.8, 11.4] at 8 bits and 1.30% [-10.5, 13.9] at 16 bits (paired 95% intervals).
Both point estimates trigger the descriptive <5% check. Both intervals extend above 5%.

## Fine-context gains by target

Cells show percent reduction [paired 95% CI]. Counts are annotated positives / negatives. Asterisks mark extra context bits. The 2-bit fine column is diagnostic only.

| Target | + / − | 2* | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Discount | 6 / 94 | -4.1 [-18.1, 9.2] | -4.6 [-19.5, 9.1] | -6.7 [-23.1, 9.2] | -5.6 [-26.0, 15.3] |
| Service | 13 / 87 | 44.3 [24.2, 62.2] | 36.4 [17.2, 55.0] | 31.9 [3.6, 57.6] | 28.7 [-0.3, 59.5] |
| Card | 14 / 86 | 34.9 [18.4, 51.4] | 28.3 [14.6, 44.5] | 15.6 [-3.1, 34.6] | 17.1 [-4.2, 37.0] |
| Quantity | 26 / 74 | 9.1 [-4.2, 21.9] | 8.1 [-3.8, 20.3] | 11.1 [-1.9, 25.0] | 18.4 [0.6, 36.1] |
| Headers | 19 / 130 | -4.5 [-18.4, 8.3] | -5.0 [-18.0, 7.2] | 1.8 [-16.9, 21.1] | 6.7 [-13.1, 26.9] |

## Full ladder

Macro averages in percent. Gain averages the five relative reductions. TV always uses the same coarse, fine and joint partitions for every policy. Global gap averages absolute prevalence errors. FPR and FNR divide by negatives and positives respectively. FP and FN are insertion and deletion masses per document. Their difference equals predicted minus actual prevalence. Matching actual prevalence equalizes these masses, with generally unequal FPR and FNR. F1 uses expected counts.

| R | Paid | Policy | FPR | FNR | FP | FN | Error | F1 | Pred + | Gap | TV coarse | TV fine | TV joint | Gain |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | PS | 12.75 | 78.23 | 10.54 | 10.78 | 21.32 | 22.00 | 14.11 | 0.62 | 1.80 | 8.24 | 12.18 | 0.00 |
| 2 | 2 | Global | 11.30 | 68.09 | 9.32 | 9.33 | 18.65 | 31.92 | 14.34 | 0.01 | 7.21 | 10.88 | 13.04 | 12.72 |
| 2 | 2 | Coarse | 11.51 | 70.22 | 9.53 | 9.53 | 19.06 | 29.76 | 14.35 | 0.10 | 0.13 | 7.11 | 11.07 | 9.92 |
| 2 | 4* | Fine | 10.99 | 66.06 | 9.09 | 8.95 | 18.03 | 33.83 | 14.49 | 0.91 | 1.00 | 1.16 | 7.82 | 15.93 |
| 2 | 7* | Joint | 11.74 | 71.60 | 9.66 | 9.64 | 19.30 | 28.89 | 14.37 | 1.32 | 2.37 | 3.54 | 4.62 | 8.85 |
| 2 | 2 | MAP | 0.00 | 100.00 | 0.00 | 14.35 | 14.35 | 0.00 | 0.00 | 14.35 | 14.35 | 14.35 | 14.35 | 34.07 |
| 4 | 4 | PS | 12.22 | 74.85 | 10.09 | 10.32 | 20.42 | 25.30 | 14.12 | 0.67 | 1.79 | 5.88 | 10.18 | 0.00 |
| 4 | 4 | Global | 11.22 | 67.77 | 9.23 | 9.24 | 18.46 | 32.24 | 14.34 | 0.01 | 7.29 | 8.99 | 11.91 | 10.82 |
| 4 | 4 | Coarse | 10.42 | 64.12 | 8.59 | 8.59 | 17.18 | 35.85 | 14.35 | 0.10 | 0.13 | 6.72 | 10.91 | 15.49 |
| 4 | 4 | Fine | 10.99 | 66.06 | 9.09 | 8.95 | 18.03 | 33.83 | 14.49 | 0.91 | 1.00 | 1.16 | 8.06 | 12.64 |
| 4 | 7* | Joint | 11.74 | 71.60 | 9.66 | 9.64 | 19.30 | 28.89 | 14.37 | 1.32 | 2.37 | 3.54 | 4.62 | 4.51 |
| 4 | 4 | MAP | 1.27 | 92.53 | 1.00 | 13.15 | 14.15 | 12.29 | 2.20 | 12.15 | 12.15 | 12.55 | 12.55 | 32.08 |
| 8 | 8 | PS | 11.86 | 71.76 | 9.78 | 9.97 | 19.75 | 28.39 | 14.16 | 0.45 | 1.94 | 5.60 | 8.62 | 0.00 |
| 8 | 8 | Global | 10.84 | 65.79 | 8.91 | 8.93 | 17.84 | 34.22 | 14.34 | 0.01 | 5.40 | 7.37 | 9.80 | 9.72 |
| 8 | 8 | Coarse | 9.99 | 60.03 | 8.21 | 8.21 | 16.42 | 39.96 | 14.35 | 0.10 | 0.13 | 6.11 | 8.98 | 16.19 |
| 8 | 8 | Fine | 10.70 | 64.53 | 8.85 | 8.71 | 17.56 | 35.12 | 14.49 | 0.91 | 1.00 | 1.16 | 5.76 | 10.74 |
| 8 | 8 | Joint | 11.90 | 72.06 | 9.78 | 9.76 | 19.54 | 28.44 | 14.37 | 1.32 | 2.37 | 3.54 | 4.62 | 0.18 |
| 8 | 8 | MAP | 2.16 | 79.20 | 1.74 | 11.41 | 13.15 | 28.43 | 4.67 | 9.68 | 9.68 | 10.61 | 10.88 | 37.37 |
| 16 | 16 | PS | 11.82 | 72.37 | 9.73 | 10.08 | 19.81 | 28.02 | 14.01 | 0.38 | 1.97 | 5.53 | 8.57 | 0.00 |
| 16 | 16 | Global | 10.96 | 66.96 | 9.03 | 9.04 | 18.07 | 33.06 | 14.34 | 0.01 | 5.09 | 7.43 | 10.17 | 8.23 |
| 16 | 16 | Coarse | 9.77 | 58.82 | 8.02 | 8.03 | 16.05 | 41.17 | 14.35 | 0.10 | 0.13 | 7.10 | 9.49 | 17.72 |
| 16 | 16 | Fine | 10.29 | 62.87 | 8.54 | 8.40 | 16.93 | 36.72 | 14.49 | 0.91 | 1.00 | 1.16 | 5.92 | 13.06 |
| 16 | 16 | Joint | 11.58 | 71.13 | 9.54 | 9.52 | 19.06 | 29.34 | 14.37 | 1.32 | 2.37 | 3.54 | 4.62 | 1.30 |
| 16 | 16 | MAP | 1.04 | 85.13 | 0.87 | 12.21 | 13.08 | 22.18 | 3.01 | 11.34 | 11.34 | 11.34 | 11.61 | 35.35 |

### What changes relative to coarse quotas?

At 16 bits, positive error differences favor coarse quotas. All entries are percentage points except the last column, which counts documents whose joint cell is absent in training.

| Target | Fine − coarse error [95% CI] | Fine − coarse TV fine | Fine TV pooled | Fine TV by fold | MAP pred + | Joint fallback |
|---|---:|---:|---:|---:|---:|---:|
| Discount | 0.87 [-1.9, 3.8] | -1.82 | 0.31 | 10.43 | 0.00 | 10 |
| Service | -2.59 [-6.5, 0.8] | -4.68 | 0.23 | 7.12 | 6.00 | 14 |
| Card | 3.73 [0.8, 7.1] | -3.77 | 0.49 | 11.70 | 2.00 | 9 |
| Quantity | -1.85 [-8.7, 4.9] | -14.52 | 2.12 | 21.25 | 3.00 | 12 |
| Headers | 4.26 [-0.3, 9.0] | -4.93 | 2.63 | 15.70 | 4.03 | 17 |

Fine quotas improve pooled TV for all five relative to coarse at 16 bits, but raise error for discount, card and headers. MAP entirely deletes discount. The joint service gain drops to −3.1% at 16 bits. Small batches give little room to rank. Twelve receipts occupy singleton fine cells and joint cells often require fallback. Pooled TV can look very small because signed fold errors cancel. Fold-specific TV exposes that effect.

### Does ranking help at the same quota?

At 16 bits, first replace PS with a constant probability equal to each fine cell’s fit quota. Then rank within the cell. The two columns add to the error saved over PS, in percentage points. Positive values favor the change. This diagnostic separates ranking from the effect of using the group frequency.

| Target | PS to constant | Constant to ranked [95% CI] |
|---|---:|---:|
| Discount | -0.39 | -0.23 [-2.4, 1.8] |
| Service | -1.21 | 4.88 [0.8, 9.3] |
| Card | 1.12 | 2.35 [-2.4, 6.6] |
| Quantity | -0.25 | 6.86 [0.2, 13.3] |
| Headers | -5.11 | 6.38 [2.2, 10.4] |

## Design and limitations

- CORD targets in order are sub.discount_price, sub.service_price, tot.creditcardprice and tot.menuqty_cnt. Field presence agrees with annotated line presence for both outcomes. Absence concerns the annotation only. FUNSD high header count means ≥6 B-HEADER spans, chosen from development counts to approximate the requested rarity.
- CORD coarse means more than one menu name. Fine adds total ≥50,000 (missing goes low) and tax presence. Joint adds the three other fields. FUNSD uses ≥200 words, then mean box height ≥15/1000 and ≥10 colon-bearing words, then ≥30 question starts, ≥30 answer starts and ≥20 outside tokens. This assumes access to structured annotations at the sender.
- Five grouped folds per corpus because CORD train200 was absent. Duplicate parsed receipts stay together. Each target has a separate packet. A ridge logistic encoder uses text statistics, boxes and non-target receipt features, excluding all four target lines and all FUNSD tags from its score. Prior-centered logits are uniformly quantized over [−4,4] with saturation. A regularized logistic receiver calibrates the decoded bin and context on four inner out-of-fold score sets. See summary.json for Brier scores and reliability bins. Calibration is estimated.
- The base packet carries 1, 3, 6, 6 context bits respectively and 1, 1, 2, 10 score bits. The same Y and posterior serve all policies within a rate. An unavailable context suffix is explicitly charged to the affected diagnostic. Fine at R=2 costs 4 bits and joint at R=2 or 4 costs 7. Only R=8 and 16 support the entire ladder within this encoding. No comparison across rates isolates rate alone.
- For a fixed full-ladder comparison, common_packet stores the same extended message across all six policies at 7, 7, 8 or 16 bits. Paid counts the prefix actually read. To check whether the suffix can be removed, solve Mq=p with M the observed conditional frequencies of base codes per cell and p the fit quotas. Even allowing arbitrary real q, the system is inconsistent in these target-fold batches 25/25 (2-bit fine), 25/25 (2-bit joint), 19/25 (4-bit joint). This test applies only to the chosen encoder.
- Each quota ranks a held-out batch within the specified cell, using fit-only empirical prevalence and equal randomization across threshold ties. Empty fit cells back off to the nearest populated parent. Policy errors integrate over randomization. Exact quota matching applies to fit targets. Validation prevalence may differ. Learned PS need not satisfy these targets, so estimation and quota error can produce negative gains. Plug-in MAP is a model-based diagnostic.
- The 2,000 paired bootstrap samples resample documents within corpus, sharing weights over attributes, rates and policies. Predictions and batch allocations stay fixed. Intervals exclude refitting uncertainty and omit undefined ratios. All per-target metrics and intervals are in summary.json.

## Exact collapse boundary

Let η=P(F=1|Y,C), p=E[η|C], H=E[p(1−p)] and V=E[Var(η|C)]. Write T for the mean integrated upper p-tail of η within each context, counting fractional ties. Equivalently T=E[minₜ {pt + E[(η−t)₊|C]}], with t chosen separately per context. Define A=T−E[p²].

For feasible q the error is 2(E[p]−E[ηq]). Moving output mass from a lower to a higher score improves the objective until the upper tail is filled. Thus PS error is 2(H−V), optimal error is 2(H−A), and **relative gain G=(A−V)/(H−V)** when PS error is positive. The exact survival condition is A ≥ 0.2H + 0.8V. Collapse requires A < 0.05H + 0.95V. When H=V both errors vanish and relative gain is undefined. Zero absolute gain occurs exactly when PS itself is a threshold optimizer, meaning at most one interior posterior value per context almost surely. Two distinct interior levels permit a strictly improving transfer.

A sharp variance bound follows from Cauchy–Schwarz. Since E[Var(q|C)] ≤ H, A ≤ √(VH). For r=√(V/H), G ≤ r/(1+r). Thus V/H ≥ 1/16 is necessary for survival and V/H < 1/361 guarantees collapse. The binary family below attains the bound. Variance alone gives no positive lower bound, as shown by erasure.

The nested model takes U uniform on 0…63, C=⌊KU/64⌋, π=10/64, pᵤ=π+s(1[U<10]−π), Z|U ∼ Bernoulli(pᵤ), Y=(U,Z), and F|Y ∼ Bernoulli((1−d)pᵤ+dZ). Only C changes down a column. Information is in bits, from differences of binary entropies. The table fixes s=0.95. The weak column includes exact errors and conditional information.

| K | I(F;C) | I(F;Y given C), weak | V, weak | PS % | OT % | Gain % d=.01 | d=.30 | d=.90 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0000 | 0.530291 | 0.118983 | 2.57 | 1.32 | 48.71 | 43.65 | 47.37 |
| 2 | 0.1488 | 0.381459 | 0.096950 | 2.57 | 2.05 | 20.43 | 31.46 | 47.37 |
| 4 | 0.3333 | 0.196972 | 0.052882 | 2.57 | 2.41 | 6.29 | 25.36 | 47.37 |
| 8 | 0.4438 | 0.086464 | 0.021154 | 2.57 | 2.41 | 6.29 | 25.36 | 47.37 |
| 16 | 0.4777 | 0.052560 | 0.014103 | 2.57 | 2.50 | 2.76 | 23.84 | 47.37 |
| 32 | 0.5302 | 0.000055 | 0.000001 | 2.57 | 2.55 | 0.99 | 23.08 | 47.37 |
| 64 | 0.5302 | 0.000055 | 0.000001 | 2.57 | 2.55 | 0.99 | 23.08 | 47.37 |

At K=1 the context is constant, so I(F;C)=0 at every contrast. The rare high-probability block aligns with cell boundaries by K=32. Further splitting then adds no context information.

The weak gain falls from 48.71% to 0.99% at constant total variance. Strong refinement keeps 47.37% despite declining within-context variance. A second binary family replaces pᵤ with its cell mean before drawing Z and F. Here V=d²H and A=dH, giving G=d/(1+d). Survival starts at d=1/4 and collapse holds for d<1/19. With s=0 and d=0.9, revealing F with probability 0.81 and otherwise erasing it gives exactly the same V=0.106787109375 as the binary model but zero gain versus 47.37%. The upper tail matters even after conditioning.

## Verification

Across 126 cells (two families, three contrasts 0/0.5/0.95, three refinements, seven K), dual formulas and finite joint enumeration agree within 2.6e-13. One million simulated draws per cell give maximum absolute error deviation 0.000875. Maximum fit quota gap is 1.1e-16. Independent recomputation of 13,176 CSV rows gives maximum discrepancy 3.7e-14. The complete paired bootstrap replays exactly. See sanity_check.json for hashes and accessed inputs.

Run run_experiment.py with the frozen CPU Python for development. The --confirm flag is reserved for authorized Phase 5 and writes separate confirmation outputs.
