# R14-P2 · Blind-2 · Phase-4 DEV screening

**KILL — G4 failed.** At review cost 0.10, observing history at A reduced expected cost from **0.714871245** to **0.710396982**. The saving of **0.004474263** fell **0.000525737** short of the 0.005 requirement. The paired intent-cluster 95% interval was **[0.000067725, 0.009194234]**. Its positive lower endpoint satisfies only one of G4's two conditions.

**Scope.** DEV-VAL has prior exploratory exposure. This was a single prospective evaluation with the rules frozen for this run. It provides development evidence only. No confirmation data were accessed. The eight gates are conjunctive. No alternative cost, model or comparison can override the primary result.

## Registered gates

| Gate | Required | Evidence on the universal neural model unless stated | Result |
|---|---|---|---|
| G1 · Channel | All pairs uniform in both laws | 6 pair tables, all 24 cells exactly 1/4, all correlations 0 | PASS |
| G2 · Thresholds | Same sign as CAL and absolute separation ≥ 0.03 | CAL +0.226947254, DEV +0.212766626 | PASS |
| G3 · Reversals | ≥ 10% at fixed H | 466/3,000 = 15.5333% at either H using CAL rules | PASS |
| G4 · Incremental value at A | Saving ≥ 0.005 and intent lower endpoint > 0 | 0.004474263 < 0.005, lower endpoint +0.000067725 | **FAIL** |
| G5 · Other blind competitors | Positive saving against the best | Fully blind DP 0.726633587, saving +0.016236605 | PASS |
| G6 · Capacity null | Zero reversals | 0/3,000 for either H at 0.5 s, also zero at both secondary costs | PASS |
| G7 · Review cost | All three point savings ≥ 0 | +0.004349118, +0.004474263, +0.004267075 in ascending cost order | PASS |
| G8 · Budget and isolation | ≤ 1,500 CPU s, zero confirmation touches | 93.938 CPU s for the full process, two permitted dataset paths, zero denied opens | PASS |

## Why the practical gate failed

The laws change the value of keeping the slot for B and C. Two erased packets can occur together under the same-state condition. Under the opposite-state condition exactly one later request loses its packet. In the latter case, the reviewer can cover that loss if A leaves the slot free. With the frozen B and C actions, the measured continuation savings on DEV were 0.438121917 for same and 0.661916278 for opposite.

The blind-at-A policy already takes the better initial action for many requests. It reviews 1,101 A requests, versus 1,295 in the same state and 829 in the opposite state. Only one of the two equally likely relations changes the blind decision for each of the 466 reversals. Thus history changes **7.7667%** of A decisions relative to this competitor. The two disjoint contributions below use observed errors to score decisions after the fact.

| Relation | Change relative to blind at A | Count | A error rate | A saving if reviewed | B+C saving if reserved | Contribution per episode |
|---|---|---:|---:|---:|---:|---:|
| Same | Review A | 194 | 0.582474 | 0.482474 | 0.438122 | +0.001434058 |
| Opposite | Reserve | 272 | 0.694853 | 0.594853 | 0.661916 | +0.003040205 |

Each contribution equals the advantage of the changed decision times count/6,000. The two contributions explain the entire G4 saving. Both are positive, but the few changed decisions and their conditional advantages limit the average gain. The primary interval includes 0.005, so the screen does not establish that the population effect is below 0.005 either. The larger gain against fully blind DP also includes the value of knowing H at B.

## Isolation, split and communication

Only the specified training pool and DEV-VAL JSON were used. Each contained 100 excluded `oos` examples. The pool had 14,944 in-scope rows across 150 intents. Within each intent, sort by SHA-256 of `re.sub(r'[^a-z0-9]+', ' ', text.lower()).strip()` encoded as UTF-8, then by stable input order. Use the first floor(4n/5) for TRAIN, which resolves the partial counts in 25 intents. The remainder goes to CAL. DEV includes 20 examples per intent. Input digests, per-intent counts and ordered ID digests are in `summary_metrics.json`.

| Split | Rows | Max original UTF-8 bytes | Mean / max local A bits | Mean / max local B or C bits | Mean local bits per episode |
|---|---:|---:|---:|---:|---:|
| TRAIN | 11,947 | 136 | 136.164 / 288 | 60.694 / 184 | 257.552 |
| CAL | 2,997 | 119 | 137.118 / 288 | 60.914 / 168 | 258.947 |
| DEV-VAL | 3,000 | 114 | 135.611 / 280 | 61.403 / 160 | 258.416 |

A sees up to the first four normalized words. B and C each have up to two normalized words locally. Counts include internal spaces and exclude framing. Prefixes are guaranteed local inputs in every arm. The two additional full packets each occupy 160 padded bytes, for 2,560 attempted channel bits per episode and 1,280 expected received bits. With DEV local prefix bits included, the corresponding means are 2,818.416 attempted and 1,538.416 available. All original payloads fit without truncation. Padding is accounted for analytically. A successful packet gives the normalized full view after decoding, and an erasure gives only the prefix view. Availability and observed length are local. H is the stipulated one-bit history observation, with timing controlled by policy, separate from payload accounting. No unsent suffix, true error or hidden channel bit enters the review rule.

## Channel and causal decisions

Every row below has mass 1/4. B is U. With H and U independent and fair, the parity of (H,B,C) is 1 under + and 0 under −.

| H | U | B | C under + | C under − | Relation under + | Relation under − |
|---:|---:|---:|---:|---:|---|---|
| 0 | 0 | 0 | 1 | 0 | opposite | same |
| 0 | 1 | 1 | 0 | 1 | opposite | same |
| 1 | 0 | 0 | 0 | 1 | same | opposite |
| 1 | 1 | 1 | 1 | 0 | same | opposite |

For each law, P(H=1), P(B=1) and P(C=1) are all 1/2. Each of HB, HC and BC has probabilities (1/4, 1/4, 1/4, 1/4) in 00, 01, 10, 11 order and correlation 0. At each H, both success probabilities are 1/2. The program asserts each equality by enumeration. The laws swap the H labels of the two relations, so their expected costs are identical. There is no doubling of the sample size.

Let D be calibrated error probability minus review cost c. Subscripts 0 and 1 denote the two-word and full views. Write Fₛ for the empirical CDF of Dₛ and mₛ = E[max(Dₛ,0)]. All policy expectations are on CAL. With a free slot, C reviews if D > 0. B knows its own state and, when H is available, infers C's state from the known law. B reviews if D exceeds m for that implied state. A compares its four-word D with the appropriate continuation value.

- V_same = ½(E[max(D₀,m₀)] + E[max(D₁,m₁)]).
- V_opp = ½(E[max(D₀,m₁)] + E[max(D₁,m₀)]).
- V_opp − V_same = ½ ∫ from m₁ to m₀ of (F₁ − F₀) dt. The code evaluates the signed integral by differencing E[max(t−Dₛ,0)] at the endpoints and checks agreement with the direct values within 1e−12. No sign inequality is assumed.
- History-Blind-at-A reviews above (V_same + V_opp)/2 and observes H immediately after A. Fully blind DP uses the mean of m₀ and m₁ at B and substitutes that mean into both maxima at A.
- Greedy reviews whenever D > 0. Selective review uses a common risk cutoff across all stages, chosen by minimum realized CAL product cost over every distinct threshold action pattern, including all and none. Equal costs prefer the smallest cutoff. The vector estimator won CAL, so the selected-risk and vector-selective columns coincide.
- All ties in decisions go to automation. A busy slot forces automation. Arrivals are at 0, 1 and 2 s. Service lasts 4 s, so at most one review fits. At 0.5 s every request has a free slot. Its optimal threshold is zero in both relations at all stages.

### Frozen neural thresholds

Values are on the D scale except the selective cutoff, which is on the risk scale. The sign is positive for all three costs. No DEV estimate is used in a policy.

| c | m₀ | m₁ | V_same | V_opp | Integral | Blind at A | Fully blind A | Selective |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.08 | 0.650763 | 0.039404 | 0.417242 | 0.651803 | +0.234561 | 0.534522 | 0.523401 | 0.440429 |
| 0.10 | 0.630806 | 0.036971 | 0.405110 | 0.632057 | +0.226947 | 0.518583 | 0.508367 | 0.440429 |
| 0.12 | 0.611014 | 0.034731 | 0.393145 | 0.612625 | +0.219480 | 0.502885 | 0.493455 | 0.440429 |

| c | DEV estimated V_same | DEV estimated V_opp | DEV signed gap | Frozen A reversals | Null reversals |
|---:|---:|---:|---:|---:|---:|
| 0.08 | 0.438787 | 0.657858 | +0.219071 | 477 | 0 |
| 0.10 | 0.425590 | 0.638356 | +0.212767 | 466 | 0 |
| 0.12 | 0.412577 | 0.619143 | +0.206566 | 464 | 0 |

G2 recomputes the functional of the frozen risk estimates on DEV. G3 counts actual actions from CAL cutoffs. The per-utterance CSV encodes review as 1 and automation as 0. Its initial blind column is the primary competitor.

## Exact cost and inference

For each fixed channel state define pᵢ as the fraction that would review with an available slot, and gᵢ as the mean of the review indicator times (observed automatic error − c). The saving over all-automatic cost is

```
g_A + (1 − p_A) [g_B + (1 − p_B) g_C].
```

This follows from independent draws with replacement for the three roles. For the capacity null the saving is g_A + g_B + g_C. Average over the four states. All-automatic expected cost is the sum of the three view-specific error means after averaging the channel. These operations integrate all 3,000³ ordered triples per state exactly up to floating-point arithmetic. No sampled episodes or rotated copies enter inference.

| Model | c | Aware | Blind at A | Fully blind | Vector selective | Greedy | Automatic | 0.5 s null | Blind at A − aware |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Neural | 0.08 | 0.692182 | 0.696531 | 0.708731 | 0.720739 | 0.841030 | 1.329000 | 0.188147 | +0.004349 |
| Neural | 0.10 | 0.710397 | 0.714871 | 0.726634 | 0.737524 | 0.807705 | 1.329000 | 0.229467 | +0.004474 |
| Neural | 0.12 | 0.727524 | 0.731791 | 0.741329 | 0.754308 | 0.809314 | 1.329000 | 0.268653 | +0.004267 |
| Linear | 0.08 | 0.694750 | 0.696404 | 0.709088 | 0.725369 | 0.878268 | 1.329333 | 0.190853 | +0.001654 |
| Linear | 0.10 | 0.712613 | 0.714885 | 0.724425 | 0.743206 | 0.859965 | 1.329333 | 0.230833 | +0.002271 |
| Linear | 0.12 | 0.730533 | 0.733062 | 0.741817 | 0.757649 | 0.836694 | 1.329333 | 0.267627 | +0.002528 |

The positive effect persists on the shared neural model and is larger than the linear diagnostic's 0.002271 at the primary cost. Neither reaches the practical cutoff. The linear diagnostic uses its own TRAIN-fitted dedicated classifiers and CAL calibration. All neural policy comparisons hold the neural classifier and risk estimator fixed.

Both paired bootstraps use 10,000 draws, independently initialized with NumPy default_rng seed 14003. The primary resamples 150 intent clusters with replacement, retaining all 20 rows of each draw. Sensitivity resamples 20 utterances with replacement within each intent. Each draw shares the weights across views and policies, recomputes the weighted moments, then forms the products. All thresholds remain frozen. Intervals are equal-tailed percentile intervals with linear quantile interpolation, conditional on training and calibration.

| c | Saving vs blind at A | Intent-cluster 95% | Stratified utterance 95% |
|---:|---:|---|---|
| 0.08 | 0.004349118 | [−0.000023833, 0.009061921] | [0.001183188, 0.007614991] |
| 0.10 | 0.004474263 | [0.000067725, 0.009194234] | [0.001328390, 0.007695696] |
| 0.12 | 0.004267075 | [−0.000471409, 0.009336883] | [0.001143811, 0.007526234] |

The primary intent lower bound is very close to zero. Both secondary intent intervals cross zero. G7 tests only the signs of the point estimates.

## Classifier and risk calibration

TRAIN alone supplies vocabulary, inverse document frequencies and supervised classifier fits. Word 1–2 grams (10,436 features) and character-within-word 3–5 grams (14,251 features) use sublinear TF and separate L2 normalization. Three dedicated linear SVMs (C = 3) teach their own views. A single PyTorch classifier uses a TF-IDF weighted embedding sum, a 256-dimensional bottleneck, additive view indicators and observed word and character counts, layer normalization, a 384-unit GELU residual branch, dropout and a 150-way head. Modality dropout is balanced by construction. Every epoch shuffles the full, two-word and four-word versions together, each seen once per training example. Prefix inputs never include omitted suffix features.

Training used 18 epochs of AdamW, batch 768, one-cycle peak learning rate 0.003, and weight decay 0.03. The objective combines 70% cross entropy with 30% temperature-squared-scaled KL distillation at temperature 2, using six times the teacher decision scores as logits. No CAL or DEV label trained the classifiers.

Per view, CAL minimizes multiclass negative log likelihood for temperature scaling. The alternative logistic estimator uses standardized temperature-scaled top probability, top-two margin, entropy, observed word count and character length. Separate fits by view encode availability. The lower CAL Brier score pooled equally over the three views determines the estimator for every action and cost. The comparison is in-sample on CAL and may favor the flexible fit. DEV is scored with both saved fits for diagnostics. Only the CAL winner controls actions.

| Model | Split | Temperature pooled Brier | Vector pooled Brier | Frozen choice |
|---|---|---:|---:|---|
| Neural | CAL | 0.104341 | 0.103421 | Vector |
| Neural | DEV | 0.111043 | 0.110224 | Vector |
| Linear | CAL | 0.108029 | 0.103500 | Vector |
| Linear | DEV | 0.114269 | 0.109905 | Vector |

| Neural split | View | Actual error | Mean vector risk | Temperature ECE | Temperature Brier | Vector ECE | Vector Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| CAL | 2 words | 0.730731 | 0.730744 | 0.053186 | 0.129553 | 0.040757 | 0.126819 |
| CAL | 4 words | 0.398732 | 0.398731 | 0.051453 | 0.142216 | 0.050462 | 0.141985 |
| CAL | Full | 0.067067 | 0.067046 | 0.011271 | 0.041254 | 0.006812 | 0.041458 |
| DEV | 2 words | 0.760667 | 0.736096 | 0.053099 | 0.126069 | 0.035833 | 0.120770 |
| DEV | 4 words | 0.459333 | 0.420242 | 0.055093 | 0.143999 | 0.053584 | 0.143621 |
| DEV | Full | 0.109000 | 0.097047 | 0.024391 | 0.063062 | 0.026319 | 0.066281 |

Reliability uses ten equal-width risk bins, left closed and right open except that the final bin includes 1. ECE weights absolute differences of mean predicted risk and observed error by bin frequency. Brier averages squared individual residuals. The vector fit underestimates four-word DEV error by 0.039091. Full-view neural DEV error is 10.90%, higher than the linear model's 7.97%. The neural model has lower DEV errors on two- and four-word prefixes than the linear model (77.53% and 47.43% linear error). These limitations preclude claiming uniform classifier superiority.

## Execution and audit ledger

The run used the requested frozen visual Python 3.10.12 interpreter, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2 and PyTorch 2.11.0+cu128 with CPU tensors only. Thread counts were set to one and deterministic PyTorch algorithms enabled. No GPU work was launched. Times below are cumulative seconds from the run, including imports. The final row is the shell measurement including startup and shutdown.

| Stage | CPU s | Wall s |
|---|---:|---:|
| Synthetic enumeration check, split, features | 5.971 | 7.545 |
| Three teachers fitted | 26.873 | 31.603 |
| Neural training complete | 88.091 | 102.056 |
| CAL fits and decisions persisted | 89.251 | 103.465 |
| Single DEV inference and product costs | 89.978 | 104.329 |
| Intent draws complete | 90.663 | 105.101 |
| Stratified draws complete | 93.087 | 107.905 |
| Metrics written | 93.091 | 107.931 |
| Entire process, 80.125 user + 13.813 system | **93.938** | **108.929** |

Total training, evaluation and inference used **1.566 CPU-minutes** of the 25-minute limit. The preliminary schema inspection, synthetic smoke checks and separate output verification are outside the process timing. The run installed the path audit hook before loading scientific libraries. It refused DEV reads until the CAL snapshot was written and synced, and prohibited a second DEV read. The two dataset opens in the execution log are the training pool and DEV-VAL, in order. Preliminary schema inspection used only the training pool. There were zero confirmation file accesses.

The script refuses to overwrite an existing freeze. Reproduction requires a separately authorized fresh run with an empty output location. This screen was not rerun. The exact model fingerprint, per-view calibration coefficients, CAL thresholds, signs, and history mappings are preserved in the snapshot. The snapshot SHA-256 is `400d4633ac54a065ab0331bc6abc75b5ac6a021cd4c0408d1fdb1ee32aeeb501`.

### Output verification

- The synthetic test compared both XOR laws, all policies and all costs to direct evaluation of every triple on a tiny population.
- Output-only checks verified the freeze against the final metrics, 3,000 unique DEV IDs, 150 groups of 20, the law permutation of actions, null actions, 240 reliability bins and 20,000 bootstrap rows. Every reported bootstrap interval was recovered from the draw file.
- A separate calculation reconstructed all neural policy costs by propagating slot availability and summing stage costs. A second calculation used differences in A decisions and conditional continuation savings to reconstruct all 60,000 paired neural savings across the three costs and two bootstrap schemes. Agreement was within 1e−12. Neither check reopened DEV.

| File | Contents |
|---|---|
| `run_r14_p2.py` | Audit hook, training, freeze, exact scoring, bootstraps and gate evaluation |
| `calibration_freeze.json` | Pre-DEV rules, fits, split and model fingerprints |
| `summary_metrics.json` | Full-precision results, gates, estimators, costs, intervals, counts and timings |
| `per_utterance_dev.csv` | IDs, intents, predictions, risks, errors and primary A actions |
| `calibration_reliability.csv` | Curve points and counts by model, calibrator, view and split |
| `bootstrap_results.csv` | Paired draws for each resampling scheme and cost |
