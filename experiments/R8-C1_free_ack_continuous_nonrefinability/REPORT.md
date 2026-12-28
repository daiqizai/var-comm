# R8-C1 | Does free causal ACK history improve continuous multi-task coding?

**KILL.** At 128/256 and 256/512 forward bits the neural history gains were −0.0390% and +0.0554%. Both simultaneous intervals include zero and exclude even +1%. The switched model incurred **47.75% and 108.71% more loss** than Classical-ACK-DP. It lost that comparison in 21 of 21 participant averages and 3 of 3 pooled seeds at each rate.

The finite witness establishes that switching can help under identical endpoint weights. The DEV21 experiment gives no evidence of a practically useful gain for the tested neural architecture. The classical allocation problem had a common optimum across histories in every fitted bank. These observations leave open the performance of more expressive or more thoroughly optimized codecs.

## Preregistered decision

| Gate | Decision | Evidence at 128/256 and 256/512 |
|---|---|---|
| C1-G1 | FAIL | Neural gains miss 5%. Simultaneous lower bounds −0.3191% and −0.3904% miss 2%. |
| C1-G2 | FAIL | Both gains against classical are negative. Even the upper bounds are below −40%. |
| C1-G3 | FAIL | Increment −0.0390 and +0.0554 percentage points. Neither reaches 2 pp with positive lower bound. |
| C1-G4 | FAIL | All eight endpoint degradations exceed 3%. The smallest simultaneous upper bound is 27.32%. |
| C1-G5 | FAIL | Both placebo intervals lie within ±1%. The first rate has no positive gain to remove. The second loses 77.58% under shuffling, below 80%. |
| C1-G6 | FAIL | 0/3 seeds and 0/21 participants win at each rate. The 4:1 sensitivity also loses at both rates. |
| C1-G7 | PASS | Integer packet lengths and prefixes verified. Shared causal history costs zero additional bits. DEV-only audit recorded zero violations. |

All gates are required. Gate decisions use unrounded values. Gains below use 100 × (1 − candidate loss / reference loss), with positive values favoring the candidate. Loss is the mean of the two task MSEs weighted by (w,1) and divided by w+1.

## Stage A | Analytical checks

For the Gaussian comparison I used two independent 128-dimensional unit-variance blocks, each with distortion D(x) = 2^(−x/64) for x continuous bits. These dimensions reproduce the historical reference. For weights (w,1), the optimal A allocation at rate T is T/2 + 32 log₂(w), clipped to [0,T]. Both task allocations are nondecreasing in T. The two single-endpoint optima therefore fit into one progressive code, giving a lower bound attained simultaneously for every forecast. This proves exactly zero allocation gain. With reversed 16:1 priorities the nesting constraint binds, so the optimizer assigns all extra bits to B and minimizes the resulting one-variable objective.

| Markov short probabilities | Stationary short | Short → long weights | 128/256 gain | 256/512 gain |
|---|---:|---|---:|---:|
| 0.70, 0.20 | 0.40 | 1:1 → 1:1 | 0.0000% | 0.0000% |
| 0.70, 0.20 | 0.40 | 4:1 → 4:1 | 0.0000% | 0.0000% |
| 0.94, 0.02 | 0.25 | 16:1 → 1:16 | 25.2712% | 16.1899% |

The finite test exhausts all 4,096 assignments of the six equiprobable points in the specified order to four leaves. Short labels are the high bit. Each reconstruction is the corresponding centroid. Distortion is mean squared Euclidean distance per point.

| Forecast | Leaf labels | Short | Long | Expected |
|---|---|---:|---:|---:|
| S | 002101 | 1.800000 | 0.861111 | 1.518333 |
| L | 023120 | 2.666667 | 0.166667 | 0.666667 |
| Fixed | 023120 | 2.666667 | 0.166667 | 1.166667 |

At the 0.40/0.60 stationary mixture the switched loss is **1.007333**, a **13.6571%** reduction. The short-favoring tree gives up long-endpoint precision. This tradeoff is possible at 1/2 bits even with identical loss at each endpoint.

## Stage B | Equal participant results

Each of the 7,352 DEV windows entered one held-out fold. Every table averages within each participant, then gives each of the 21 participants and each of the three seeds equal weight. “Residual” uses 1:1 weights after removing both cross-task linear projections and retraining. The paired single-endpoint models have separate fits and assume advance knowledge of the realized rate. They are diagnostic references.

| Expected loss | 1:1 low | 1:1 high | 4:1 low | 4:1 high | Residual low | Residual high |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical-Fixed-DP | 0.1515072 | 0.0857429 | 0.2303347 | 0.1320232 | 0.1935720 | 0.1173688 |
| Classical-ACK-DP | 0.1515072 | 0.0857429 | 0.2303347 | 0.1320232 | 0.1935720 | 0.1173688 |
| Classical endpoint pair | 0.1515072 | 0.0857429 | 0.2303347 | 0.1320232 | 0.1935720 | 0.1173688 |
| Neural-Fixed-Matryoshka | 0.2237602 | 0.1790563 | 0.3266945 | 0.2613101 | 0.2639414 | 0.2150478 |
| Neural-ACK-Switched | 0.2238474 | 0.1789571 | 0.3267434 | 0.2615178 | 0.2642386 | 0.2158462 |
| Neural endpoint pair | 0.2169285 | 0.1726131 | 0.3175851 | 0.2524983 | 0.2565737 | 0.2071717 |
| Neural retrained placebo | 0.2238048 | 0.1791878 | 0.3265018 | 0.2612813 | 0.2634430 | 0.2156688 |
| Neural shuffled | 0.2239227 | 0.1790341 | 0.3268462 | 0.2616366 | 0.2644120 | 0.2159557 |
| Neural swapped | 0.2240236 | 0.1790643 | 0.3271287 | 0.2617808 | 0.2645916 | 0.2160637 |

Low denotes 128/256 bits and high denotes 256/512. The neural endpoint pair improves on the fixed progressive neural model by 3.0532% and 3.5984%, even with perfect endpoint knowledge. This provides an empirical scale for the nesting penalty. Separate training can also change optimization error, so this gap cannot bound every possible codec. The classical endpoint pair matches its progressive model.

### Primary contrasts and simultaneous 95% intervals

Gains and endpoint degradation are percentages. The increment and removal margin are percentage points. A positive endpoint degradation means neural reconstruction is worse.

| Contrast | Low | Low 95% CI | High | High 95% CI |
| --- | ---: | ---: | ---: | ---: |
| Neural ACK vs fixed | -0.0390 | [-0.3191, 0.2411] | 0.0554 | [-0.3904, 0.5013] |
| Classical ACK vs fixed | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] |
| Neural minus classical history gain | -0.0390 | [-0.3191, 0.2411] | 0.0554 | [-0.3904, 0.5013] |
| Neural ACK vs classical ACK | -47.7470 | [-54.7096, -40.7845] | -108.7136 | [-123.2249, -94.2022] |
| Retrained placebo vs neural fixed | -0.0199 | [-0.3488, 0.3090] | -0.0734 | [-0.6774, 0.5305] |
| Shuffled vs neural fixed | -0.0726 | [-0.3529, 0.2077] | 0.0124 | [-0.4303, 0.4552] |
| Swapped vs neural fixed | -0.1177 | [-0.3988, 0.1634] | -0.0045 | [-0.4552, 0.4463] |
| 0.2 × neural gain minus shuffled gain | 0.0648 | [-0.1597, 0.2893] | -0.0013 | [-0.3551, 0.3524] |
| Short A degradation | 23.7413 | [20.1605, 27.3220] | 57.2056 | [50.5382, 63.8730] |
| Short B degradation | 115.5893 | [98.6026, 132.5761] | 183.1549 | [159.0480, 207.2618] |
| Long A degradation | 56.7854 | [46.3707, 67.2002] | 150.4323 | [123.4677, 177.3970] |
| Long B degradation | 196.9585 | [171.7260, 222.1910] | 315.9138 | [285.1719, 346.6558] |
| ACK advantage, seed 11 | -47.1134 | [-54.3987, -39.8282] | -107.5520 | [-121.9786, -93.1255] |
| ACK advantage, seed 29 | -47.7235 | [-54.9085, -40.5385] | -109.0039 | [-123.9269, -94.0808] |
| ACK advantage, seed 47 | -48.4090 | [-55.2867, -41.5312] | -109.5943 | [-124.6596, -94.5289] |
| ACK advantage, 4:1 | -41.8559 | [-47.8948, -35.8170] | -98.0847 | [-111.9740, -84.1954] |

The shuffle fraction divides by the primary history gain, so it is undefined when the gain is nonpositive and unstable when it is close to zero. At the high rate the residual gain is +0.0124%. The removal margin interval spans zero. The gate uses the prespecified point threshold for removal.

### Endpoint MSE at 1:1

The short-endpoint mixture over histories is (0.70, 0.30) and the long-endpoint mixture is (0.20, 0.80), obtained by conditioning on actual arrival. Under the placebo both use (0.40, 0.60). The endpoint CSV also preserves every history separately.

| Rate and method | Short A | Short B | Long A | Long B |
| --- | ---: | ---: | ---: | ---: |
| 128/256 Classical-Fixed-DP | 0.3654039 | 0.0273446 | 0.2259770 | 0.0172148 |
| 128/256 Classical-ACK-DP | 0.3654039 | 0.0273446 | 0.2259770 | 0.0172148 |
| 128/256 Classical endpoint pair | 0.3654039 | 0.0273446 | 0.2259770 | 0.0172148 |
| 128/256 Neural-Fixed-Matryoshka | 0.4521348 | 0.0589140 | 0.3541138 | 0.0510544 |
| 128/256 Neural-ACK-Switched | 0.4521555 | 0.0589521 | 0.3542990 | 0.0511208 |
| 128/256 Neural endpoint pair | 0.4391870 | 0.0577807 | 0.3429160 | 0.0488672 |
| 128/256 Neural retrained placebo | 0.4520528 | 0.0590757 | 0.3540377 | 0.0512260 |
| 128/256 Neural shuffled | 0.4520374 | 0.0592379 | 0.3544872 | 0.0510715 |
| 128/256 Neural swapped | 0.4519877 | 0.0593550 | 0.3548038 | 0.0510463 |
| 256/512 Classical-Fixed-DP | 0.2259770 | 0.0172148 | 0.1131334 | 0.0105484 |
| 256/512 Classical-ACK-DP | 0.2259770 | 0.0172148 | 0.1131334 | 0.0105484 |
| 256/512 Classical endpoint pair | 0.2259770 | 0.0172148 | 0.1131334 | 0.0105484 |
| 256/512 Neural-Fixed-Matryoshka | 0.3550823 | 0.0490929 | 0.2833519 | 0.0440524 |
| 256/512 Neural-ACK-Switched | 0.3552484 | 0.0487445 | 0.2833227 | 0.0438722 |
| 256/512 Neural endpoint pair | 0.3429160 | 0.0488672 | 0.2730793 | 0.0411091 |
| 256/512 Neural retrained placebo | 0.3551983 | 0.0490673 | 0.2835158 | 0.0442663 |
| 256/512 Neural shuffled | 0.3552649 | 0.0490068 | 0.2834382 | 0.0438276 |
| 256/512 Neural swapped | 0.3552231 | 0.0490742 | 0.2836541 | 0.0436954 |

### Robustness and residualization

Wins compare Neural-ACK-Switched with Classical-ACK-DP. “History” compares each ACK codec with its own fixed version.

| Task and bits | Neural history % | Classical history % | ACK advantage % | Seeds | Participants |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1:1 128/256 | -0.0390 | 0.0000 | -47.7470 | 0/3 | 0/21 |
| 1:1 256/512 | 0.0554 | 0.0000 | -108.7136 | 0/3 | 0/21 |
| 4:1 128/256 | -0.0150 | 0.0000 | -41.8559 | 0/3 | 0/21 |
| 4:1 256/512 | -0.0795 | 0.0000 | -98.0847 | 0/3 | 0/21 |
| Residual 128/256 | -0.1126 | 0.0000 | -36.5066 | 0/3 | 0/21 |
| Residual 256/512 | -0.3713 | 0.0000 | -83.9042 | 0/3 | 0/21 |

Removing linear predictability in both directions leaves the neural history gains negative at both rates. The spectral task is still a deterministic nonlinear function of the source. This diagnostic cannot establish independence of the tasks.

### Primary results by seed

| Rate, seed | Neural fixed | Neural ACK | Classical ACK | Neural history % | ACK advantage % | Participants won |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128/256, 11 | 0.2231943 | 0.2236326 | 0.1520137 | -0.1963 | -47.1134 | 0/21 |
| 128/256, 29 | 0.2245289 | 0.2239707 | 0.1516148 | 0.2486 | -47.7235 | 0/21 |
| 128/256, 47 | 0.2235575 | 0.2239391 | 0.1508932 | -0.1707 | -48.4090 | 0/21 |
| 256/512, 11 | 0.1784462 | 0.1786563 | 0.0860778 | -0.1178 | -107.5520 | 0/21 |
| 256/512, 29 | 0.1805820 | 0.1796734 | 0.0859665 | 0.5031 | -109.0039 | 0/21 |
| 256/512, 47 | 0.1781408 | 0.1785415 | 0.0851843 | -0.2249 | -109.5943 | 0/21 |

### Primary gains by participant

Each entry uses the ratio of losses averaged over the three seeds. “History” compares neural ACK to neural fixed. “Advantage” compares neural ACK to classical ACK.

| Participant | Windows | Low history % | Low advantage % | High history % | High advantage % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 347 | -0.2608 | -47.3840 | 0.5744 | -105.7548 |
| 3 | 341 | 0.4041 | -50.8426 | -0.2937 | -119.5734 |
| 5 | 302 | -0.1760 | -46.1370 | 0.1778 | -102.2526 |
| 6 | 325 | 0.3136 | -31.1659 | 1.4735 | -76.8552 |
| 7 | 308 | -0.2903 | -44.2723 | -0.5548 | -102.8011 |
| 8 | 281 | 0.4184 | -44.9295 | -0.4389 | -102.7083 |
| 11 | 316 | 0.1029 | -61.2500 | -0.5769 | -138.3104 |
| 14 | 323 | -0.3187 | -44.0202 | 0.2704 | -102.2075 |
| 15 | 328 | -0.5101 | -60.6904 | -0.5796 | -137.1386 |
| 16 | 366 | -0.5701 | -60.4260 | -2.4968 | -137.6639 |
| 17 | 368 | 0.8681 | -60.4576 | 0.9762 | -138.2390 |
| 19 | 360 | 0.3262 | -39.8792 | -0.6091 | -91.1404 |
| 21 | 408 | -0.2632 | -63.0033 | 0.0427 | -130.9485 |
| 22 | 321 | -0.1641 | -50.6379 | 0.1095 | -108.8877 |
| 23 | 372 | -0.5805 | -31.2471 | -0.0172 | -76.4907 |
| 25 | 409 | 1.1760 | -53.4464 | 0.1526 | -138.9805 |
| 26 | 392 | -0.2190 | -58.3055 | -0.6688 | -134.5791 |
| 27 | 376 | -1.2409 | -59.4796 | 0.3757 | -126.9328 |
| 28 | 382 | -0.0275 | -59.6609 | 0.2214 | -137.6642 |
| 29 | 344 | 0.2274 | -63.6821 | 1.2748 | -131.2025 |
| 30 | 383 | 0.1190 | -55.1603 | 0.6431 | -132.0677 |

## Execution and interpretation

### Fold isolation and shared source

The supplied UCIHAR-DEV21 manifest assigns three whole participants to each of seven folds. The other 18 participants train each fit. Only the six body acceleration and gyroscope streams, participant IDs and manifest were read as data. All six signal hashes matched. Overlapping windows stay inside their participant for both evaluation and resampling. No activity label enters a codec.

A is the flattened 6 × 128 window. B uses real FFT bins 1–64 per axis, grouped into eight consecutive groups of eight, with DC excluded and Nyquist included. Each feature is the natural log of 1e−10 plus the sum of squared magnitudes divided by 128. Each task is centered per coordinate and divided by one pooled training RMS, giving unit average coordinate variance. For the residual diagnostic, ordinary least squares fits A from B and B from A on the original standardized training targets. Both predictions are subtracted separately. Each residual task is scaled again using training participants. All models are refitted. The encoder can derive every feature from the completed window. Neither target enters the receiver.

### Classical transform and exact discrete optimization

K-means with four restarts partitions training windows in the task space scaled by √(w/768) and √(1/48). The encoder selects the nearest cluster. Its two-bit ID starts the prefix. Each local orthogonal bank has 16 private A directions, eight private B directions and 168 joint principal directions of the remaining subspace. Successive residual-sign splits at empirical cell centroids give scalar paths of depth zero through six. Per-coordinate costs are empirical training squared errors. Omitted directions add a constant before decoder refitting.

For each local bank, two integer DPs independently minimize cost at capacities Rs−2 and Rl−2. Their probability-weighted sum is a lower bound for the constrained minimum. When each coordinate's short depth is at most its long depth, the two minimizers attain that bound, certifying the exact optimum at p = 0.40, 0.70 and 0.20. If they conflict, the coupled DP tracks short and additional bits and enumerates all nested depth pairs. Nonincreasing costs permit filling both budgets exactly.

**All 504 local problems** (126 fold × seed × task × rate combinations, four clusters each) attained the independent lower bound. None needed the fallback. A separate exhaustive test checked both paths on small random costs, including a non-nesting case. Ridge correction uses the quantized training coordinates with a 0.12 penalty on standardized features around PCA synthesis. Up to four one-bit exchanges per endpoint search among the best 16 donors and recipients under the frozen refit, respecting nesting. The higher-probability endpoint goes first. Changed allocations receive a new ridge fit. This local search is heuristic. Exactness applies to the additive DP objective before the decoder refit. The final two ACK allocations differed in 0/504 cases. Unconstrained single-endpoint optimizations used the same classical bank and attained the same test losses.

### Neural training and controls

Both progressive variants and the retrained placebo use the same 144 training PCA scores for A and all 48 B coordinates, scaled to the weighted MSE objective. The discarded A subspace contributes a parameter-independent error, included in evaluation on the full 768 coordinates. The model uses linear skips and 96-unit SiLU branches, hard sign indices with a tanh straight-through gradient, and zero-filled missing refinement positions. A centered history indicator changes encoder hidden gains and bit thresholds and shifts the decoder. It takes values +0.6 and −0.4 in the switched models and zero in the fixed model. The fixed model retains the same parameters, with its history-dependent terms inactive. No mode is selected from untransmitted information.

The paired models have 185,696 parameters at the low rate and 333,664 at the high rate. All use seeds 11, 29 and 47, batch size 256, 12 epochs of AdamW, learning rate 0.003 then 0.0008 for the last three epochs. Histories during training are sampled independently of source at stationary mass 0.40. The short loss gets weight 0.70 or 0.20 for switched training, and 0.40 for fixed or placebo training. Independent neural endpoint references each optimize only their own length. The PCA front end, binary bottleneck and finite training budget constrain this challenger. The large deficit against local classical transforms cannot isolate a fundamental limit of neural coding.

Every held-out window is evaluated under both histories and both endpoints. The joint weights in order (S short, S long, L short, L long) are (0.28, 0.12, 0.12, 0.48). Fixed outputs are shared across histories. Under the retrained independent-history placebo the weights are (0.16, 0.24, 0.24, 0.36). Classical placebo training reduces to p = 0.40 in both histories. For shuffling, each window contributes five equal-mass labels, two S and three L. A seeded permutation across each held-out fold reassigns the labels at both codec ends, keeping the true conditional channel probabilities attached to their original positions. Swapping reverses both codec labels. These controls reuse the actual decoded predictions of the switched model. No channel outcomes are simulated.

### Inference and bit accounting

A paired participant bootstrap uses the same 10,000 draws of 21 participant IDs with replacement for every contrast (NumPy seed 80147). Within each draw the statistic is a ratio of participant means, after averaging seeds except for single-seed contrasts. For each nonconstant contrast, absolute bootstrap deviations from the observed statistic are divided by its bootstrap standard deviation. The upper empirical 95th percentile of the maximum across the family is 2.765590. Intervals use that common multiplier times each standard deviation. Constant contrasts have zero width. The family includes the 32 entries of the primary contrast table, including the 4:1 advantage. These intervals describe participant resampling of fixed out-of-fold predictions. They do not include refitting uncertainty or independent confirmation on a new cohort.

| Forward bits | Received mean | Classical prefix | Classical extra | Neural prefix | Neural extra | ACK overhead |
|---|---:|---|---:|---:|---:|---:|
| 128/256 | 204.8 | 2 ID + 126 path bits | 128 | 128 | 128 | 0 |
| 256/512 | 409.6 | 2 ID + 254 path bits | 256 | 256 | 256 | 0 |

Each neural index is one bit. The classical decoder parses the cluster ID and then the associated table of path depths, which depends only on that ID, the shared history and the prearranged operating point. Both progressive decoders consume packed byte prefixes. The short and full packet checks cover **2,646,720** decoded instances across all tasks, including separate endpoint references. Paired controls reuse those outputs. Packet equality, integer widths and decoding checks run during evaluation. The saved ledger records lengths, counts and allocation vectors. Individual raw packets and fitted models are not archived.

The Python audit hook loads before data access in each process. The guard log records zero blocked attempts and the DEV file digests. The independent verifier checked 3,402 participant × seed × model × setting rows of endpoint losses, both aggregate CSVs, allocation vectors, packet accounting, source and input hashes, bootstrap intervals and all gate decisions. It passed. Results are DEV-only.

## Reproduction

Run from this experiment directory with the specified CPU interpreter. On a fresh run omit `--resume`. To reuse the local worker outputs from this run, add `--resume` to the Stage B invocation. The workers use one numerical thread each under the eight-thread environment.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache"
mkdir -p .cache
py=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$py" -B run_stage_a.py
"$py" -B run_stage_b.py --jobs 6
"$py" -B verify.py
```

The [Stage A summary](results/stage_a_summary.json), [Stage B summary and bit ledger](results/stage_b_summary.json), [gate decisions](results/gate_verdict.json) and [guard log](results/holdout_guard_log.json) accompany the [endpoint cells](results/stage_b_endpoints.csv), [seed means](results/stage_b_by_seed.csv) and [participant means](results/stage_b_per_participant.csv). In the endpoint columns uppercase S/L denotes history, lowercase s/l denotes arrival, and A/B denotes task. CF, CA, CO denote classical fixed, ACK and endpoint pair. NF, NA, NO, NP denote neural fixed, ACK, endpoint pair and placebo.
