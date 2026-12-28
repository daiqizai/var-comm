# R2-P2 · FSDD dev · KILL

Across 2,000 recordings, the estimated Regime I advantage over optimized MDS was **+0.1637 pp** (paired 95% CI [-0.3160, +0.6211]). The opposite advantage in II was **+0.9669 pp** ([+0.7321, +1.2386]). Only 1/4 speakers had both signs. Neither effect reached its registered magnitude. With a fallible sender, the Regime I advantage changed sign. Confirmation was not run.

## Decision

The primary comparison uses the genie sender, conditional top-2 ambiguity, and the unrestricted Regime I code frozen across channels. Positive gaps favor this code in I and favor MDS in II. The explicitly duplicated code and the II-adapted code are separate comparisons.

| Gate | Criterion | Observed | Verdict |
|---|---|---|---|
| G1 | Toy error < 1e−9 | 5.551e-17 | PASS |
| G2 | I gains ≥3 pp over MDS and ≥2 pp over each UEP | +0.1637, +12.0626, +8.6761 pp | KILL |
| G3 | II MDS gain ≥1.5 pp | +0.9669 pp | KILL |
| G4 | Permutation removes ≥70% of positive I gain | 5811.8750% | PASS |
| G5 | Both signs on ≥75% of speakers, conformal reversal and imperfect sender | 1/4 speakers, 0/8 conformal comparisons, imperfect gaps -0.2353 and +1.2584 pp | KILL |

The control increased I ambiguity by +9.5140 pp relative to SemCode. Removal divides this increase by the observed MDS gain, without clipping. A value over 100% means the control performed worse than MDS. A small denominator with an interval spanning zero makes that ratio unstable.

## Exact binary witness

Each XOR difference 1, 2 or 3 defines a matching of four classes, with mass 0.16, 0.18 or 0.66. A, B and C are high bit, low bit and parity. All 4,096 mappings were scored. The ABC reference in I uses the exact fraction 1/6.

| Book | I | II | iid |
|---|---|---|---|
| AAA | 16.0000% | 37.0000% | 26.5000% |
| ABC | 16.6667% | 25.0000% | 25.0000% |
| AAB | 11.0000% | 29.0000% | 20.7500% |
| optimum | 11.0000% | 25.0000% | 20.7500% |

## Speech and split checks

Pooled top-1 accuracy was 63.2500% for degraded RX and 68.7500% for clean TX. All ten digits are included. The top pairs below count unordered first and second choices when one is true.

| Speaker | RX | TX | Top-2 n | Top-3 n | 90% mass n | I gap pp | II gap pp |
|---|---|---|---|---|---|---|---|
| george | 62.8000% | 74.4000% | 394 | 443 | 478 | +1.2267 | +0.0000 |
| jackson | 70.2000% | 85.6000% | 432 | 476 | 471 | +2.6235 | +0.2894 |
| lucas | 50.8000% | 47.4000% | 378 | 427 | 447 | -0.3086 | +0.7937 |
| nicolas | 69.2000% | 67.6000% | 425 | 459 | 490 | -2.9020 | +2.7059 |


| Speaker | 1st pair | 2nd | 3rd | 4th | 5th |
|---|---|---|---|---|---|
| george | 3/8 (40) | 1/5 (35) | 6/8 (34) | 5/9 (33) | 6/7 (32) |
| jackson | 1/4 (67) | 1/9 (45) | 0/4 (41) | 0/2 (37) | 6/7 (26) |
| lucas | 6/7 (63) | 1/5 (37) | 2/3 (36) | 6/8 (32) | 0/3 (24) |
| nicolas | 1/5 (50) | 2/3 (44) | 2/6 (43) | 7/8 (41) | 1/9 (41) |

## All channels and senders

All rates are mask averages. Ambiguity is conditional on truth in the candidate set. The 90% set is the shortest sorted prefix with at least that posterior mass and can be a singleton. For imperfect TX a false candidate can match the sent label even if truth was excluded. Failure counts either a collision or an incompatible true label within the same top-2 subset. Top-1 error uses the fused posterior on all utterances.

### Genie sender

| Method | Channel | Top-2 | Top-3 | 90% mass | Failure (2) | Top-1 error |
|---|---|---|---|---|---|---|
| MDS-Rand | I | 8.4919% | 17.0729% | 22.3400% | 8.4919% | 6.0167% |
| MDS-Rand | II | 25.0000% | 25.0000% | 19.8568% | 25.0000% | 9.1875% |
| MDS-Rand | iid | 18.8689% | 25.3047% | 26.6835% | 18.8689% | 9.1063% |
| MDS-Opt | I | 4.3994% | 12.2345% | 21.0498% | 4.3994% | 4.7583% |
| MDS-Opt | II | 25.0000% | 25.0000% | 19.8568% | 25.0000% | 9.1875% |
| MDS-Opt | iid | 15.7996% | 21.6759% | 25.7158% | 15.7996% | 8.1625% |
| UEP-Opt | I | 16.2983% | 28.0055% | 34.2082% | 16.2983% | 9.7667% |
| UEP-Opt | II | 31.4917% | 36.0665% | 33.0726% | 31.4917% | 13.0000% |
| UEP-Opt | iid | 24.7238% | 33.5042% | 35.5846% | 24.7238% | 11.9187% |
| UEP-Marg | I | 12.9118% | 24.7553% | 31.5129% | 12.9118% | 9.7250% |
| UEP-Marg | II | 30.0798% | 34.6676% | 31.5483% | 30.0798% | 13.2125% |
| UEP-Marg | iid | 22.1839% | 31.0665% | 33.5631% | 22.1839% | 11.8875% |
| Repetition | I | 25.9669% | 44.2659% | 52.8632% | 25.9669% | 15.2500% |
| Repetition | II | 44.4751% | 58.1994% | 59.5042% | 44.4751% | 20.6250% |
| Repetition | iid | 35.2210% | 51.2327% | 56.1837% | 35.2210% | 17.9375% |
| SemCode-Dupl | I | 2.8852% | 11.0342% | 27.0060% | 2.8852% | 5.2417% |
| SemCode-Dupl | II | 25.9362% | 29.2382% | 31.8399% | 25.9362% | 11.2250% |
| SemCode-Dupl | iid | 14.6716% | 20.8864% | 30.8324% | 14.6716% | 8.5500% |
| SemCode-Unrestricted-I | I | 4.2357% | 11.3850% | 24.4168% | 4.2357% | 4.9000% |
| SemCode-Unrestricted-I | II | 25.9669% | 27.3823% | 26.8160% | 25.9669% | 10.4250% |
| SemCode-Unrestricted-I | iid | 15.6845% | 21.1357% | 28.5989% | 15.6845% | 8.2750% |
| SemCode-Unrestricted-II | I | 10.8451% | 18.7258% | 25.8572% | 10.8451% | 6.5250% |
| SemCode-Unrestricted-II | II | 25.1074% | 25.4155% | 23.5286% | 25.1074% | 9.6500% |
| SemCode-Unrestricted-II | iid | 20.6415% | 26.5789% | 29.6196% | 20.6415% | 9.5187% |
| GeomPerm-Control | I | 13.7497% | 24.5217% | 31.2787% | 13.7497% | 9.1400% |
| GeomPerm-Control | II | 30.3560% | 34.2105% | 31.5893% | 30.3560% | 12.6488% |
| GeomPerm-Control | iid | 23.3333% | 31.7327% | 34.3790% | 23.3333% | 11.7406% |


### Imperfect sender

| Method | Channel | Top-2 | Top-3 | 90% mass | Failure (2) | Top-1 error |
|---|---|---|---|---|---|---|
| MDS-Rand | I | 19.8077% | 33.1671% | 39.8639% | 29.9877% | 31.9333% |
| MDS-Rand | II | 34.4843% | 39.8338% | 39.3028% | 43.6464% | 32.5875% |
| MDS-Rand | iid | 28.9365% | 39.8476% | 43.0673% | 38.0985% | 32.4438% |
| MDS-Opt | I | 17.0350% | 30.0462% | 39.1569% | 27.5118% | 31.9833% |
| MDS-Opt | II | 34.4843% | 39.8338% | 39.3028% | 43.6464% | 32.5875% |
| MDS-Opt | iid | 26.8570% | 37.5069% | 42.5371% | 36.2416% | 32.4813% |
| UEP-Opt | I | 26.0487% | 41.6436% | 47.8703% | 35.9832% | 32.8667% |
| UEP-Opt | II | 39.5795% | 48.2964% | 47.7200% | 48.0203% | 33.2625% |
| UEP-Opt | iid | 33.6172% | 46.2050% | 49.0721% | 42.5952% | 33.1437% |
| UEP-Marg | I | 25.0460% | 40.3970% | 46.2177% | 33.4663% | 33.6667% |
| UEP-Marg | II | 39.6102% | 48.1163% | 46.9777% | 47.2683% | 33.8500% |
| UEP-Marg | iid | 32.8653% | 45.2701% | 47.8327% | 40.7075% | 33.7437% |
| Repetition | I | 33.0264% | 53.6288% | 59.5970% | 42.3573% | 33.9000% |
| Repetition | II | 49.7698% | 65.2216% | 64.5546% | 56.7680% | 34.6125% |
| Repetition | iid | 41.3981% | 59.4252% | 62.0758% | 49.5626% | 34.2563% |
| SemCode-Dupl | I | 16.1449% | 29.1320% | 42.6211% | 26.4375% | 32.2500% |
| SemCode-Dupl | II | 35.7888% | 43.5596% | 46.6596% | 44.3063% | 33.1625% |
| SemCode-Dupl | iid | 26.1971% | 36.9321% | 45.4865% | 35.4435% | 32.6875% |
| SemCode-Unrestricted-I | I | 17.2703% | 29.7507% | 41.2425% | 27.1741% | 31.9167% |
| SemCode-Unrestricted-I | II | 35.7428% | 42.1191% | 43.5578% | 44.3063% | 32.7875% |
| SemCode-Unrestricted-I | iid | 27.0411% | 37.3753% | 44.2869% | 35.9960% | 32.4188% |
| SemCode-Unrestricted-II | I | 22.0483% | 35.1524% | 42.6387% | 32.4023% | 32.6417% |
| SemCode-Unrestricted-II | II | 34.5918% | 40.2216% | 41.5695% | 43.7385% | 32.6875% |
| SemCode-Unrestricted-II | iid | 30.6246% | 41.3712% | 45.3606% | 39.9171% | 32.9813% |
| GeomPerm-Control | I | 24.9274% | 39.7553% | 45.4807% | 33.6045% | 32.8383% |
| GeomPerm-Control | II | 39.3094% | 47.4100% | 46.4051% | 46.8969% | 33.1588% |
| GeomPerm-Control | iid | 33.2382% | 45.5194% | 47.9109% | 41.1502% | 33.2044% |

### Paired uncertainty

Gaps are comparator minus unrestricted I in I and iid, with signs reversed in II. The paired bootstrap uses the same 2,000 resamples of whole utterances for every method, recomputing conditional denominators. Speaker intervals enumerate ordered resamples of speakers and use equal speaker weights. These intervals condition on fitted models and thresholds. The speaker count is too small for reliable inference about new speakers.

| Sender | Channel | Comparator | Top-2 pp | Utterance 95% | Macro pp | Cluster 95% |
|---|---|---|---|---|---|---|
| genie | I | MDS-Opt | +0.1637 | [-0.3160, +0.6211] | +0.1599 | [-1.8698, +1.9251] |
| genie | I | UEP-Opt | +12.0626 | [+10.9124, +13.1855] | +12.1998 | [+6.0262, +18.6932] |
| genie | I | UEP-Marg | +8.6761 | [+7.5719, +9.7506] | +8.6715 | [+8.1814, +9.1248] |
| genie | I | GeomPerm-Control | +9.5140 | [+8.8596, +10.1189] | +9.5963 | [+7.4978, +12.2115] |
| genie | I | SemCode-Dupl | -1.3505 | [-1.7872, -0.8987] | -1.3035 | [-3.1433, -0.0756] |
| genie | II | MDS-Opt | +0.9669 | [+0.7321, +1.2386] | +0.9472 | [+0.1447, +2.1017] |
| genie | iid | MDS-Opt | +0.1151 | [-0.2537, +0.4610] | +0.1127 | [-1.4023, +1.4294] |
| imperfect | I | MDS-Opt | -0.2353 | [-0.7197, +0.2747] | -0.2712 | [-2.1881, +1.6457] |
| imperfect | I | UEP-Opt | +8.7784 | [+7.6350, +9.9124] | +8.8060 | [+3.2343, +14.8095] |
| imperfect | I | UEP-Marg | +7.7757 | [+6.7807, +8.8248] | +7.6882 | [+5.5142, +10.0083] |
| imperfect | I | GeomPerm-Control | +7.6570 | [+6.9807, +8.3425] | +7.6307 | [+6.4985, +8.8600] |
| imperfect | I | SemCode-Dupl | -1.1254 | [-1.5393, -0.7250] | -1.0869 | [-2.8308, -0.1627] |
| imperfect | II | MDS-Opt | +1.2584 | [+0.9780, +1.5540] | +1.2721 | [+0.1736, +2.3706] |
| imperfect | iid | MDS-Opt | -0.1842 | [-0.5482, +0.2015] | -0.2106 | [-1.6411, +1.2198] |

## Conformal calibration

For each code and mask we multiply RX probabilities by the sum of P(TX digit | true digit) over digits consistent with the received symbols, then normalize. Genie uses identity. Imperfect TX uses empirical clean predictions on the geometry split with 0.5 added per cell. This approximation ignores residual dependence of the two views given the label. For each mask the cutoff on 1 − fused probability is order statistic ceil((n+1)(1−α)) of true-label scores. Ties are included. A singleton accuracy is correct singleton mass divided by all singleton mass. Sets may be empty.

Coverage checks use realized pooled coverage at each nominal target. Comparisons require both methods in both regimes to meet the target and both size gaps to be strictly positive. Discrete scores, especially perfect two-packet decoding, can produce conservative coverage. Equal nominal targets need not give identical realized coverage. No test labels were used to readjust thresholds after evaluation.

| Calibration and α (%) | Pooled cells meeting target | Minimum | Maximum |
|---|---|---|---|
| cross_05 | 0/54 | 47.6167% | 88.5125% |
| cross_10 | 0/54 | 33.8917% | 83.9875% |
| target_05 | 54/54 | 95.0500% | 98.9375% |
| target_10 | 44/54 | 89.7875% | 97.4000% |

Cross calibration uses unseen utterances from the classifier's training speakers. It undercovers on new voices. Target calibration swaps two random halves of 250 so each test score uses the other half for calibration only. This requires labeled target examples and provides no evidence of zero-shot transfer.

| Split and α (%) | TX | Regime | MDS size | Cover | Singleton acc. | Sem I size | Cover | Singleton acc. | Size gap |
|---|---|---|---|---|---|---|---|---|---|
| cross_05 | genie | I | 0.782167 | 77.6667% | 99.2968% | 0.656833 | 65.3667% | 99.5179% | +0.125333 |
| cross_05 | genie | II | 0.945500 | 88.5125% | 94.4699% | 0.755375 | 69.4750% | 93.0130% | -0.190125 |
| cross_05 | imperfect | I | 0.575333 | 49.2333% | 85.5736% | 0.581500 | 49.1000% | 84.4368% | -0.006167 |
| cross_05 | imperfect | II | 0.639125 | 51.7250% | 81.8711% | 0.635125 | 50.6250% | 80.6223% | -0.004000 |
| cross_10 | genie | I | 0.695833 | 69.3583% | 99.6766% | 0.538833 | 53.7750% | 99.7989% | +0.157000 |
| cross_10 | genie | II | 0.858750 | 83.9875% | 97.8020% | 0.631750 | 61.2875% | 97.0123% | -0.227000 |
| cross_10 | imperfect | I | 0.380917 | 34.8667% | 91.5336% | 0.385417 | 34.7417% | 90.1405% | -0.004500 |
| cross_10 | imperfect | II | 0.389250 | 34.9000% | 89.6596% | 0.404500 | 35.4000% | 87.5155% | +0.015250 |
| target_05 | genie | I | 1.095667 | 97.6000% | 98.1634% | 1.048750 | 95.1250% | 97.3116% | +0.046917 |
| target_05 | genie | II | 1.844125 | 98.9375% | 99.4716% | 1.823375 | 95.3250% | 98.2809% | -0.020750 |
| target_05 | imperfect | I | 4.078000 | 95.3833% | 93.6993% | 4.235750 | 95.4833% | 94.0549% | -0.157750 |
| target_05 | imperfect | II | 4.003000 | 95.3750% | 92.4488% | 4.129750 | 95.5375% | 92.8900% | +0.126750 |
| target_10 | genie | I | 1.010250 | 94.9000% | 96.9213% | 0.949667 | 90.0917% | 96.6573% | +0.060583 |
| target_10 | genie | II | 1.486875 | 97.4000% | 98.6915% | 1.417000 | 89.8875% | 97.8818% | -0.069875 |
| target_10 | imperfect | I | 2.886167 | 90.2333% | 89.3071% | 2.976667 | 90.2500% | 89.6238% | -0.090500 |
| target_10 | imperfect | II | 2.796750 | 90.3125% | 87.8212% | 2.867000 | 90.1375% | 88.0000% | +0.070250 |

## What the search learned

Words are in digit order 0 through 9. Duplicate columns count identical partitions up to relabeling. Unsafe pairs share at least two symbols. Zero unsafe pairs means every pair of packets decodes. All methods always send three two-bit symbols with zero feedback.

| Speaker | Method | Words | Distinct | Duplicate columns | Unsafe pairs | Fit I | Fit II |
|---|---|---|---|---|---|---|---|
| george | MDS-Opt | 011 330 202 123 022 213 231 000 312 132 | 10 | 0 | 0 | 4.2649% | 25.0000% |
| george | SemCode-Dupl | 000 111 112 221 222 000 001 113 330 332 | 9 | 1 | 8 | 3.4792% | 26.1785% |
| george | SemCode-Unrestricted-I | 212 130 133 300 003 312 122 231 011 023 | 10 | 0 | 3 | 3.0864% | 25.1684% |
| george | SemCode-Unrestricted-II | 133 122 223 030 311 332 110 320 001 110 | 9 | 0 | 1 | 9.9888% | 25.0000% |
| jackson | MDS-Opt | 231 220 321 000 312 011 213 123 132 303 | 10 | 0 | 0 | 4.5763% | 25.0000% |
| jackson | SemCode-Dupl | 000 111 222 331 333 000 113 222 220 333 | 7 | 1 | 8 | 3.2203% | 26.5254% |
| jackson | SemCode-Unrestricted-I | 023 301 103 332 232 023 221 110 000 232 | 8 | 0 | 4 | 2.8249% | 25.1695% |
| jackson | SemCode-Unrestricted-II | 123 132 301 220 203 030 012 322 110 021 | 10 | 0 | 0 | 8.5876% | 25.0000% |
| lucas | MDS-Opt | 011 132 202 123 220 321 312 000 033 213 | 10 | 0 | 0 | 4.2373% | 25.0000% |
| lucas | SemCode-Dupl | 000 111 222 331 332 000 110 223 001 332 | 8 | 1 | 8 | 2.8249% | 26.0169% |
| lucas | SemCode-Unrestricted-I | 212 033 101 020 100 222 233 311 012 100 | 9 | 0 | 6 | 2.3729% | 25.0847% |
| lucas | SemCode-Unrestricted-II | 001 023 131 113 333 103 222 210 002 331 | 10 | 0 | 4 | 7.4011% | 25.0000% |
| nicolas | MDS-Opt | 231 213 011 123 022 321 202 000 330 132 | 10 | 0 | 0 | 4.1526% | 25.0000% |
| nicolas | SemCode-Dupl | 000 111 220 331 332 000 112 223 003 332 | 8 | 1 | 8 | 3.1987% | 26.2626% |
| nicolas | SemCode-Unrestricted-I | 222 101 123 011 010 222 100 333 332 010 | 8 | 0 | 6 | 2.8058% | 25.5892% |
| nicolas | SemCode-Unrestricted-II | 231 301 133 030 222 312 303 213 110 011 | 10 | 0 | 1 | 10.9989% | 25.0000% |

No unrestricted I solution duplicated a whole partition. Three folds reused at least one complete word. Only Jackson's II solution separated every digit pair on every two-packet mask. All II fits attained the 25% training floor because unobserved confusion edges carry no weight. The II objective therefore permits solutions that fail to decode unseen pairs. On Nicolas, the I code gives 0 and 5 the same word and also merges 4 and 9. The held-out I advantage there was -2.9020 pp.

The explicit duplicate family achieved 2.8852% top-2 ambiguity in I and 25.9362% in II. It did better on I test top-2 than the unrestricted fit despite higher training loss. The unrestricted result also loses to MDS for the 90% mass set in I. Choosing a different winner from these test comparisons would change the experiment.

## Reproduction and audit

Each training speaker supplies 30, 10 and 10 examples per digit to classifier fitting, geometry and sender confusion, and cross calibration respectively. The first split fits standardized RBF kernel ridge classifiers. Temperature scaling uses inner speaker-held-out predictions there. Geometry uses predictions from classifiers that never fit those examples. The held-out speaker never contributes to model or codebook selection.

Features use 25 ms windows at 10 ms hops, 28 log-mel bands and 14 MFCCs, means, dispersions, five segment means and temporal differences. RX receives a sixth-order 1,450 Hz low-pass view with 20 ms edge attenuation and 10 dB AR(1) noise (coefficient 0.88). The seed is derived from the filename. Packet masks are uniform within each size. I mixes sizes 1 and 2 equally, II mixes 0 and 2 with weights 1/4 and 3/4, and iid gives each mask 1/8. Each packet arrives with probability 1/2.

A training edge counts a covered top-2 pair. With k shared coordinates, its costs are (k + choose(k,2))/6 in I and (1 + choose(k,2))/4 in II. MDS uses (a,b,a XOR b). Branch and bound optimizes assignment exactly using an injective assignment lower bound. UEP-Opt balances both partitions by prior with a digit-order tie break and identifies every digit jointly. UEP-Marg gives the highest marginal-error digits the smaller coarse groups, then separates group members. Repetition sends the prior-balanced coarse partition three times. Dupl enumerates partitions for the best single A, then minimizes I loss for B given A. Unrestricted search uses 48 random starts, 1,400 annealing proposals per start, full-word coordinate descent and pair swaps. It includes feasible baseline candidates and carries no global optimality claim. Raw fits are recorded. The control jointly permutes the geometry and optimizer labels ten times per fold, preserving the solution under relabeling. Only the code is relabeled at evaluation. The test distribution stays fixed.

The CSV has one row per utterance, regime, method and sender. Blank conditional rates mean the candidate set missed truth. Control rows average ten codes. The summary contains all method and speaker estimates, paired differences, intervals, cutoffs, codebooks and fold audits. The sanity file records every pooled and speaker coverage check and dataset access counts.

Executed in this directory with the frozen Python interpreter.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python run_experiment.py --mode dev
```

The separate dev-only deployment fit uses all four speakers with the same three disjoint splits. Its compressed artifact and script hashes are in dev_lock.json. Explicit confirm mode verifies the seal before reserving the single-shot confirmation directory. It uses locked cross calibration only. No holdout manifest or holdout audio was opened in dev.
