# R5-P1 · Channel-conditioned visual context retrieval

**DEV ONLY · STOP.** A noisy bit bought about 42 percentage points of exact pair recovery against the tested blind codes. The advantage barely moved with historical complexity. Exchanging rows and columns produced almost the same reversal after spatial shuffling. An archive that already knows the delivered pair needs no new feedback. These results do not support learned retrieval or confirmation.

## Decisions

| Gate | Result | Evidence and criterion |
|---|---|---|
| P1-G1 · analytical | PASS | 45.0120268% ≤ 45.0121%, achievable ≥ 87.3000%, gap ≥ 42.287973 pp. All three strict regimes proved below. |
| P1-G2 · real-data advantage | FAIL | **Executable threshold PASS** across both datasets, both endpoints and all sizes. Worst gap 41.59 pp ≥ 10 and worst lower limit 40.71 pp ≥ 5 across six blind comparisons. Full strongest-encoder claim unverified. The unsmoothed distribution permits 100% and a fitted law cannot certify deployment. |
| P1-G3 · entropy interaction | FAIL | Need ≥ 8 pp and lower 95% limit > 0. Historical interaction -0.79 to 1.00 pp. Realized length interaction -0.10 to 3.43 pp. |
| P1-G4 · reversal | PASS | Both directions ≥ 8 pp, including clean and noisy feedback. Preserved 68.37 to 80.00 pp, shuffled 69.81 to 80.00 pp. |
| P1-G5 · practicality | FAIL | At 3 ms with double reverse energy the decoupled gain is 21.28 to 38.58 pp. At 1.5 ms feedback misses the deadline. ACK visibility removes all incremental value, 0.000 pp. |

The G2 numerical test is reported separately from the stronger universal interpretation in the frozen protocol. FAIL here means the full claim is uncertified. No measured joint code came close to closing the gap. G3 and the shared-network kill condition independently stop advancement.

## Exact finite-block calculation

At n = 64, p = .30 and r = .90, S(192,129,.30) = 0.000171811253143. The review bound is .45 + .70 S = 0.450120267877200. The one-bit row code gives .90 × .97 = .873. The certified difference is 42.287973212 pp. Bounds below are probabilities. The review column truncates at one. The stronger column also uses four-region intersections. LB denotes an achievable lower bound under 3% crossover.

| p | h | S₃ | Review-cap | Stronger-cap | Universal-LB | Overlap-LB | Row-LB |
|---|---|---|---|---|---|---|---|
| 0.100 | 0.468996 | 0.999851196388 | 1.000000000 | 0.908871116 | 0.5145045 | 0.9255531 | .873 |
| 0.150 | 0.609840 | 0.915957306865 | 1.000000000 | 0.533328721 | 0.07289846 | 0.5801266 | .873 |
| 0.180 | 0.680077 | 0.594632791541 | 0.866242954 | 0.501546354 | 0.01214921 | 0.2868159 | .873 |
| 0.200 | 0.721928 | 0.321080359676 | 0.674756252 | 0.500113711 | 0.002925133 | 0.1451418 | .873 |
| 0.300 | 0.881291 | 0.000171811253 | 0.450120268 | 0.450034362 | 2.149882e-07 | 0.0003797869 | .873 |

See `analytical_table.csv` for unclipped numbers and `finite_curves.csv` for 45 points from n = 8 to 2048. The limits need not describe n = 64 accurately. For instance at p = .15 the overlap lower bound is below raw specialization.

## Why the analytical result holds

This section concerns independent uniform historical bits and independent Bernoulli changes with probability p ≤ 1/2. Conditional on all four current descriptors, D still has its original law. Demands are independent of the source. There is one response, no timing side channel and at most one binary symmetric feedback use with crossover ε = .03. Condition on any public or private coins, even revealing them to the converse decoder.

### Counting with arbitrary archive encoders

At fixed side information and a fixed feedback branch, each possible response determines one estimate for each demand. If two are right, their estimates agree wherever they overlap and recover the union. There are at most K = 2ᵇ guesses of that union across all responses. The best list of K strings of length m takes the largest probabilities first. Let t be the first weight whose cumulative multiplicity reaches K. Then

S(m,b,p) = Σ_{w<t} C(m,w) pʷ (1−p)^(m−w) + [K−Σ_{w<t} C(m,w)] pᵗ (1−p)^(m−t).

The implementation sums exact integer numerators before conversion to floating point. Projection cannot decrease the attainable list mass. In particular each intersection costs at most S₃ = S(3n,2n+1,p), and the two opposite-pair intersections cost at most S₄ = S(4n,2n+1,p).

For a realized set of correct demands, count its largest weight once, bounded by the maximum marginal demand weight. Each remaining demand is charged to its pair with that largest one, at the smaller weight. Summing over all six pairs yields .45 + (.45 + 5 × .05) S₃. Replacing the opposite-pair terms gives .45 + .50 S₄ + .20 S₃. Also each orientation has two success indicators summing to at most one plus their product, so .5 + .5 S₄ is another upper bound. Truncate at one. These are exact evaluations of bounds, not equality claims for the operational optimum.

### Achievable probabilities and limits

A b-row random binary syndrome matrix on one region collides on any two distinct inputs with probability 2⁻ᵇ. From HX and surviving Y compute HD = HX ⊕ HY. Try errors in decreasing probability order with deterministic ties. A rank-j string succeeds with probability at least max(0, 1−(j−1)/2ᵇ) by a union bound. Average this over probabilities to obtain L(n,b). Some fixed matrix attains at least L. Reuse it on independent regions so pair success is at least L². This is a code existence argument. The visual experiment uses actual fixed matrices.

For b/n above h = H₂(p), the information density per bit converges in probability to h by the law of large numbers. With probability tending to one the string has rank ≤ 2^(n(h+δ)), giving vanishing collision error for sufficiently small positive δ. Below h any list of size 2ᵇ covers at most the probability of information density below h−δ plus 2^(b−n(h−δ)). Both vanish. Apply this to unions as well. The extra reliable bit does not change these strict limits.

* **h < 1/2.** Send floor(n/2) checks for each region. Decode just the requested two using their own current views. This approaches one, the trivial converse, without feedback. Adaptive can ignore its bit and tie.
* **1/2 < h < 2/3.** Opposite-pair intersections vanish. Blind success is at most .5 in the limit. Send floor(2n/3) checks apiece for {1,2,3} to cover R0 and C0, attaining .5 asymptotically. Adaptive also uses {2,3,4} for R1 and C1. Only the two demanded regions are decoded. Correct feedback gives the finite lower bound (1−ε)L(n,floor(2n/3))² and limit .97. For a converse, give fusion the actual branch as well as all Y. Except on an event of probability ≤ 4 S₄ (two orientations × two branches), each branch can satisfy at most one row and one column demand. For each orientation the two branch slots either cover both demands once, contributing at most 1−ε conditional on that orientation, or repeat one for at most 1/2. Thus .97 + 4 S₄ suffices.
* **h > 2/3.** All distinct-demand intersections vanish. Blind can serve the most probable pair raw and achieves the limiting upper bound .45. For two branches, except with probability ≤ 12 S₃, each can serve at most one demand. Two different targets give at most (1−ε) times the sum of the two largest weights. Repeating one gives at most .45. Sending raw R0 or R1 realizes at least .9(1−ε) = .873. Swap orientations when columns dominate.

The branch argument holds even if fusion chooses its request bit from its observations, since for fixed X,Y each demand induces one preferred branch and the noisy channel bounds its probability. For noiseless feedback replace ε by zero. For general r replace .45 by max(r,1−r)/2 and .9 by max(r,1−r). No boundary claim at equality. Finite curves use conservative floors and can favor specialization even inside the middle regime. The tabulated 1/2 and 2/3 thresholds concern this source law only.


## Dev measurements

### Source checks

All 1,024 LEVIR crops belong to 64 separate 16-row blocks. Embedded names verify one parent and each suffix 0–15 exactly once per block across both dates and label. Sorting suffixes numerically matters. Mean absolute historical border mismatch was 15.33 in column-major order, 49.98 in row-major order and 55.63 against the next parent. Consecutive crop mean-luminance gaps were 16.60 within blocks vs 24.45 across boundaries. OSCD contributed 349 complete tiles from all 14 cities covering 87.73% of their pixels. Right and bottom remainders were excluded. Full-city densities are in `run_metadata.json`.

| Dev | n | XOR-rate | Bits/bit | Mask-fraction | Corr(XOR,mask) | Corr(length,mask) | Corr(roughness,length) |
|---|---|---|---|---|---|---|---|
| levir | 16 | 0.328 | 0.853 | 0.042 | 0.294 | 0.275 | 0.517 |
| levir | 32 | 0.336 | 0.792 | 0.042 | 0.297 | 0.213 | 0.710 |
| levir | 64 | 0.344 | 0.772 | 0.042 | 0.318 | 0.184 | 0.822 |
| oscd | 16 | 0.183 | 0.657 | 0.024 | -0.049 | -0.077 | 0.285 |
| oscd | 32 | 0.190 | 0.631 | 0.024 | -0.067 | -0.128 | 0.323 |
| oscd | 64 | 0.195 | 0.626 | 0.024 | -0.043 | -0.140 | 0.391 |

Values are pooled over held-out units. Correlations are Pearson coefficients. LEVIR shows modest positive semantic association. On OSCD the correlations with change labels are weak and negative. Even exact recovery of this luminance descriptor has limited semantic value.

### Exact recovery at 3% feedback crossover

Preserved images, raw Row at r = .9 and raw Col at r = .1. Joint denotes the inner-selected blind code. All intervals are paired 95% percentile intervals on the difference in percentage points. The fitted cap is model-dependent.

| Dev | n | r | Adaptive% | Joint% | Δ-pp | Crop-95% | Parent/city-95% | Fitted-cap% |
|---|---|---|---|---|---|---|---|---|
| levir | 16 | 0.900 | 87.597 | 45.508 | 42.089 | [41.89, 42.25] | [41.82, 42.29] | 49.448 |
| levir | 16 | 0.100 | 87.596 | 45.356 | 42.240 | [42.11, 42.35] | [42.11, 42.34] | 49.448 |
| levir | 32 | 0.900 | 87.328 | 45.083 | 42.245 | [42.13, 42.31] | [42.14, 42.30] | 48.530 |
| levir | 32 | 0.100 | 87.328 | 45.029 | 42.299 | [42.28, 42.32] | [42.27, 42.33] | 48.530 |
| levir | 64 | 0.900 | 87.300 | 45.000 | 42.300 | [42.30, 42.30] | [42.30, 42.30] | 48.500 |
| levir | 64 | 0.100 | 87.300 | 45.000 | 42.300 | [42.30, 42.30] | [42.30, 42.30] | 48.500 |
| oscd | 16 | 0.900 | 88.453 | 44.742 | 43.711 | — | [42.27, 45.49] | 60.577 |
| oscd | 16 | 0.100 | 88.454 | 46.862 | 41.591 | — | [40.71, 42.19] | 60.577 |
| oscd | 32 | 0.900 | 87.564 | 45.530 | 42.034 | — | [41.58, 42.33] | 53.699 |
| oscd | 32 | 0.100 | 87.564 | 45.186 | 42.378 | — | [42.28, 42.45] | 53.699 |
| oscd | 64 | 0.900 | 87.425 | 45.100 | 42.325 | — | [42.24, 42.38] | 52.344 |
| oscd | 64 | 0.100 | 87.425 | 45.057 | 42.368 | — | [42.32, 42.41] | 52.344 |

The smallest gap against the fitted upper bound was 27.88 pp with a minimum lower limit of 26.37 pp. These intervals resample observed units conditional on fitted models. They do not quantify model misspecification. The exact train-law optimizer and the projected-MAP challenger are broken out separately in `geometry_sweep.csv`.

### Which gains depend on complexity?

The low and high columns show measured predictive lengths and recovery gains for the **historical** split. Interaction = high gain minus low gain, in pp.

| Dev | n | r | Low-length | High-length | Low-Δ | High-Δ | Interaction | Parent/city-95% |
|---|---|---|---|---|---|---|---|---|
| levir | 16 | 0.900 | 0.808 | 0.907 | 42.058 | 42.124 | 0.066 | [-0.16, 0.34] |
| levir | 16 | 0.100 | 0.808 | 0.907 | 42.275 | 42.199 | -0.077 | [-0.35, 0.12] |
| levir | 32 | 0.900 | 0.729 | 0.860 | 42.204 | 42.290 | 0.085 | [-0.05, 0.31] |
| levir | 32 | 0.100 | 0.729 | 0.860 | 42.308 | 42.290 | -0.018 | [-0.06, 0.02] |
| levir | 64 | 0.900 | 0.700 | 0.848 | 42.300 | 42.300 | 0.000 | [-0.00, 0.00] |
| levir | 64 | 0.100 | 0.700 | 0.848 | 42.300 | 42.300 | 0.000 | [-0.00, 0.00] |
| oscd | 16 | 0.900 | 0.618 | 0.701 | 44.082 | 43.288 | -0.794 | [-3.40, 1.07] |
| oscd | 16 | 0.100 | 0.618 | 0.701 | 41.125 | 42.124 | 0.999 | [-0.56, 2.66] |
| oscd | 32 | 0.900 | 0.592 | 0.671 | 41.758 | 42.325 | 0.567 | [0.00, 1.32] |
| oscd | 32 | 0.100 | 0.592 | 0.671 | 42.345 | 42.413 | 0.068 | [-0.08, 0.19] |
| oscd | 64 | 0.900 | 0.588 | 0.665 | 42.376 | 42.270 | -0.105 | [-0.23, 0.03] |
| oscd | 64 | 0.100 | 0.588 | 0.665 | 42.431 | 42.300 | -0.131 | [-0.21, -0.03] |

With mask-density strata the interaction ranged from -1.17 to 0.59 pp. Mask and realized length are diagnostics available after observation. At LEVIR n = 64 the noisy gain is essentially the constant .873 − .45, so some paired intervals collapse to a point.

### Geometry, paired with the same shuffled scenes

Each entry is preferred minus opposite raw orientation, noisy feedback, in pp. Reversal persists after permutation. This is largely the consequence of the demand weights. It gives little evidence for a useful interaction with directional correlation.

| Dev | n | r | Preserved-pp | Shuffled-pp | Difference-pp |
|---|---|---|---|---|---|
| levir | 16 | 0.900 | 75.252 | 75.214 | 0.038 |
| levir | 16 | 0.100 | 75.251 | 75.211 | 0.039 |
| levir | 32 | 0.900 | 77.373 | 77.411 | -0.038 |
| levir | 32 | 0.100 | 77.373 | 77.411 | -0.038 |
| levir | 64 | 0.900 | 77.600 | 77.600 | 0.000 |
| levir | 64 | 0.100 | 77.600 | 77.600 | 0.000 |
| oscd | 16 | 0.900 | 68.369 | 69.814 | -1.445 |
| oscd | 16 | 0.100 | 68.373 | 69.818 | -1.445 |
| oscd | 32 | 0.900 | 75.484 | 75.929 | -0.445 |
| oscd | 32 | 0.100 | 75.488 | 75.933 | -0.445 |
| oscd | 64 | 0.900 | 76.599 | 77.044 | -0.445 |
| oscd | 64 | 0.100 | 76.599 | 77.044 | -0.445 |

### Actual codes and pixel utility

Preserved, r = .9. Recovery entries are probabilities. F1 and IoU are micro scores on surviving pixels. Missing archive predicts no changes and gives zero for both metrics. ACK uses the actual pair.

| Dev | n | Raw-clean | Raw-noisy | Compressed-noisy | Overlap-noisy | Blind | Blind-F1/IoU | Raw-noisy-F1/IoU | ACK-F1/IoU |
|---|---|---|---|---|---|---|---|---|---|
| levir | 16 | 0.903 | 0.876 | 0.411 | 0.147 | 0.455 | 0.0974/0.0512 | 0.1051/0.0555 | 0.1069/0.0565 |
| levir | 32 | 0.900 | 0.873 | 0.227 | 0.050 | 0.451 | 0.0943/0.0495 | 0.1028/0.0542 | 0.1045/0.0552 |
| levir | 64 | 0.900 | 0.873 | 0.121 | 0.008 | 0.450 | 0.0941/0.0494 | 0.1020/0.0538 | 0.1037/0.0547 |
| oscd | 16 | 0.912 | 0.885 | 0.719 | 0.437 | 0.447 | 0.0587/0.0303 | 0.0664/0.0343 | 0.0687/0.0356 |
| oscd | 32 | 0.903 | 0.876 | 0.594 | 0.212 | 0.455 | 0.0573/0.0295 | 0.0702/0.0364 | 0.0726/0.0377 |
| oscd | 64 | 0.901 | 0.874 | 0.452 | 0.095 | 0.451 | 0.0579/0.0298 | 0.0732/0.0380 | 0.0757/0.0393 |

The overlap theorem does not guarantee high finite-length performance for the implemented byte codes. Compression can lose many exact matches. False positives from luminance differences dominate the pixel metric. OSCD measures annotated scene change, with no separate building-only class supplied.

### Resources and architecture

At one energy unit per bit, 3% feedback crossover and a 3 ms deadline, decoupled gains ranged from 41.59 to 43.71 pp. At 1.5 ms they were -45.26 to -42.99 pp. With reverse energy doubled, the corresponding ranges were 21.28 to 38.58 and -45.26 to -42.99 pp. These are scenario calculations, not hardware measurements. Shared metadata identifies the surviving pair, so a 2n-bit raw reply succeeds with probability one whether the extra bit is present or absent. The additional feedback can be ignored even if corrupted.

## Protocol and limits

### What each terminal knows

The archive sees X alone and the law of the channel. Before feedback the decoupled archive sees no realization. Fusion knows the surviving indices and their current Y. For blind decoding only, fusion receives the other two Y for free. Both protocols are scored on **all 2n bits of the demanded pair simultaneously**. The blind encoder cannot use those Y. Conditional coding uses linearity, H(X ⊕ Y) = HX ⊕ HY. All predictions are built from transmitted bits, permitted current descriptors and fixed codebooks. True D appears in training, scoring and diagnostics. Forward transmission is reliable.

R0, R1, C0, C1 have probabilities r/2, r/2, (1−r)/2, (1−r)/2. Each quadrant belongs to one row and one column, hence receives exactly .5. We integrate the four demands and both crossover states exactly. The shuffled control uses one seeded permutation per scene, common to X, Y and scoring labels, fixed over code lengths, folds and channels. No exchange occurs across units.

* Row asks for R0 on R0 or C0, otherwise R1. Col asks for C0 on R0 or C0, otherwise C1. Off-axis demands therefore have one requested quadrant in common. Missing X defaults to Y. A flip swaps the archive response. Fusion interprets the reply according to its sent request. No flip flag or region header is sent.
* Raw sends n bits per requested region. Compressed sends 7n/8 parity bits per region with n/4 reserved zero padding to retain the same charged budget. This variant tests actual compression with no credit for unused capacity. Overlap uses {1,2,3} for R0 or C0 and {2,3,4} for R1 or C1. Divide 2n checks as evenly as possible in listed order, first positions receiving the remainder. Each region is decoded separately. Fusion needs no Y outside the demanded pair.
* The blind encoder sends exactly 2n+1 checks. The ordinary current links attempt 4n bits and deliver 2n. The blind decoder's extra 2n of genie information have no charge. Fixed slots, ordering, n, r and codebooks are agreed offline. Incremental headers, indices, CRC and retransmission bits are zero. There is no uncharged reverse metadata in the decoupled scenario. Real packet setup, coding energy and deployment of codebooks are outside the bit model.
* A serialized 1 Mbit/s link, 1 ms propagation each way and zero compute delay give 1 + (2n+1)/1000 ms for blind and 2 + (1+2n)/1000 ms for adaptive from the arrival decision. Common camera time cancels. For reverse energy price 2 the adaptive budget becomes 2n−1 forward checks (n and n−1) and one reverse bit. Both then consume 6n+1 normalized energy units including cameras. Missed deadlines fall back to Y alone. Shared ACKs are assumed immediately visible, so a raw answer takes 1 + 2n/1000 ms. Shared with-bit and without-bit use the same optimal response. Both ACK paths serialize the actual archive pair. The optional reverse bit can be sent concurrently and ignored. The shared no-bit path costs 6n including cameras. Sending the redundant bit costs 6n plus the reverse price. With a hard energy cap the optional bit can simply be skipped. A causal ACK path with its own delay could differ. See `practicality.csv`.

### Features, grouping and estimates

Each independent image is split into TL, TR, BL, BR. The quadrant grids have 4×4, 4×8 or 8×8 equal cells. A bit is one if cell mean 299R + 587G + 114B exceeds its own quadrant mean. This is a fixed zero threshold on standardized luminance, including a deterministic all-zero tie convention. It needs no dataset calibration. No comparison across dates occurs until X and Y exist. D is exactly their XOR. Labels are read separately for scoring and descriptive splits only. LEVIR had nine pixels of value 156 and one of 254 besides 0/255. We score values above 127 as change. OSCD labels are 0/1. The detector broadcasts each recovered XOR bit to its entire cell. Pixel counts are summed with channel probabilities before constructing micro F1 and IoU. There is no oracle removal of incorrect replies.

Use group number modulo five for LEVIR, modulo seven for OSCD. OSCD city ID is the dev row index, with nonoverlapping 128×128 tiles starting at the upper left. Training and evaluation share no parent or city. An inner validation split holds out every fourth sorted training group starting at the first. Medians and probability tables use the corresponding training groups only. Primary historical complexity is the fraction of unequal horizontal and vertical neighbors inside X quadrants. High means strictly above the training median. Realized code length and annotation density each use their own training median. None of these splits chooses an encoder.

Predict D in row-major order conditioning on the current Y bit, left and upper Y and already coded left and upper D. Missing neighbors have a distinct sentinel. Pool within training folds, with one half count per binary outcome per context. The held-out mean of −log₂ probability is an ideal conditional coding length per source bit, a cross-entropy estimate, not the true entropy or a transmitted variable-length stream. Predictive length and raw bit error are distinct statistics. The estimator can miss long-range structure.

For each comparison resample with replacement 10,000 times using the same draws for both methods, preserving all units of a sampled cluster. LEVIR uses both 1,024 individual draws and 64 parent draws. OSCD uses 14 city draws and ratios of summed tile scores to tile counts. City-balanced point differences are also saved. For interactions, compute the high and low means inside each common resample before subtraction. The intervals are pointwise percentiles, conditional on the trained folds. There is no refit, multiplicity correction or guarantee that 14 cities capture new domains.

### Blind optimization and the scope of the converse

The primary search has two stages. First, for systematic and parity components, enumerate every integer four-region allocation with sum 2n+1, including zeros. The counts are 3,264, 23,936 and 183,040 for the three n. An exact table of inner validation pair successes under minimum-weight decoding scores all such allocations jointly for each r. Eight-bit blocks receive check counts as evenly as possible. Systematic checks expose bits. For each intermediate check count a seed fixes 96 full-rank GF(2) matrices and the code with highest component MAP mass under a design probability .20 is used. This design choice generates no image errors. Non-systematic interleaving uses corresponding bit positions across four regions or eight seeded global permutations followed by those binary checks.

Second, re-evaluate allocation winners, balanced allocations, all six raw-pair-plus-one allocations, each three-region omission and the nine joint interleavers using the exact joint training histogram of D. For each residual syndrome, aggregate counts by demanded pair and choose the most probable pair (MAP). When no training observations match, all outputs have zero empirical mass. The primary fallback is the exact joint minimum-weight leader of each component. The supplementary Blind-Projected challenger fits eight-bit histograms with 32 pooled pseudo-observations and a uniform prior of total mass one on the pooled counts. It sums each coset over nuisance bits to maximize demanded probability under that product fallback. It was added after the primary run to challenge unseen-syndrome behavior. Original rows are checked for equality. No held-out outcome selects a coding policy.

Blind-Universal-Syndrome-Joint chooses the largest inner validation score, preferring training injectivity on ties. Blind-Train-Opt restricts selection to codes separating every distinct training D. Its empirical success is exactly one on every fold, a certificate of **global optimality on that finite empirical support**, including against nonlinear alternatives. The generalizing search has no global optimality guarantee on a new population. Inner winners can underperform individual families on evaluation. The gate checks all six reported blind competitors separately. No selection is made per evaluation scene.

For any law conditional on Y, the same list converse applies separately to each demand union. There are at most 1,024 empirical atoms, far fewer than even 2³³ guesses. Thus literal training-histogram top-K mass equals one. In fact for N distinct sample strings, the probability of any collision under a random b-row linear map is at most N(N−1)/2^(b+1), below one here. A fitted training dictionary can be perfect and useless on unseen scenes. The actual experiment never trains a decoder on test-fold strings.

For a nondegenerate sensitivity analysis, bin current Y neighbor roughness at its training median. In each bin form a conditional law with 5% mass on that bin's exact joint training D histogram and 95% on a full-support independent Bernoulli backoff. Estimate its parameter by (number of ones + .5)/(number of bits + 1), capped at .5. The bin and all probabilities are determined from training data and current Y. For each union, marginalize the empirical atoms, remove their multiplicities as **distinct strings** from the binomial shells, include those atoms' entire mixture mass, then fill the remaining K slots in decreasing probability order. An assertion checks that even the smallest empirical increment exceeds the cutoff shell probability. This computes exact list mass for the fitted distribution up to floating-point arithmetic. Per held-out Y use the smaller of the weighted six-intersection bound and .5 + .5 S₄. This limits **every** blind encoder under that model. Arbitrary real dependencies can invalidate the model. Model assumptions cannot be converted into a distribution-free upper confidence bound by bootstrapping the fitted scores.

## Reproduction and files

From this directory use the specified frozen Python environment and disable bytecode caches. The first two commands using the runner perform the sanity check and complete CPU evaluation. Evaluation verifies the sanity receipt, input hashes and source identity. Verification and reporting read only local artifacts.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/.cache" XDG_CACHE_HOME="$PWD/.cache" HOME="$PWD/.cache"
mkdir -p .cache
py=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$py" -B run.py --mode dev --sanity
"$py" -B -u run.py --mode dev > dev.log
"$py" -B verify.py
"$py" -B deliver.py
```

* `levir_per_unit.csv` and `oscd_per_unit.csv` have one row per scene, length and spatial condition. Fields X, Y and D are hexadecimal bytes with little-endian bit order inside each byte. Permutations and groups are zero-based. The low four bits of each exact field are R0, R1, C0, C1 respectively. The tp_fp fields hold four alternating pixel-count pairs in that same order. Subtract TP from the corresponding two quadrants' positive counts to recover FN. Mix clean and flipped counts at .97/.03 before weighting demands. Packing indices 0–3 denote demands.
* `codes.csv` gives candidate identities, inner scores, train MAP accuracy, injectivity and held-out syndrome hit counts. A hit need not imply the correct source string. `folds.csv` contains test groups and cutoffs. `descriptors.csv`, `geometry_sweep.csv` and `complexity_strat.csv` contain the diagnostics, all five channel laws and confidence limits. In geometry rows, success and pixel metrics refer to method, while gap and interval columns refer to method minus vs in percentage points.
* `history/v1` preserves initial diagnostics, two interrupted attempts and the first completed comparison. One check rejected ten intermediate mask pixels. Another caught an incorrect bootstrap array shape before producing results. The rerun included a 10,000-draw shape assertion and constant-effect bootstrap check. The second run adds projected MAP, full-city densities, a matched border control and per-unit packing parameters. The final run replays archive bytes independently with and without redundant ACK-side feedback for both crossover states. Earlier code and logs are retained in `history/v2`. `verification.json` records the independent raw-count replay and comparison against the first complete run.
* `audit_access.json` combines Python audit events and explicit stat/lstat records for dev, sanity, inspection, validation and report generation. The reader opens only allowlisted dev files and passes in-memory bytes to Arrow and Pillow. The hook is an application audit, not a kernel trace of interpreter startup, native libraries or shell commands. Confirmation is disabled in this build even with a supplied path. No confirmation command was run. `dev_lock.json` binds code, inputs and results, excluding itself and the external session transcript.
