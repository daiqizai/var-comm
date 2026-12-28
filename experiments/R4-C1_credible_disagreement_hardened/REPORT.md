# R4-C1 · Development challenge

**C1-A fails.** At the two independently selected channel states, immediate gains fit inside the nominal equivalence margin. The risk reduction against confidence-aware local deferral falls short of 0.010. Verification is already common at the noisy endpoint.

**C1-B fails.** Free exact state knowledge helps in short blocks. At the primary length of 50 packets, the advantage falls below 0.005. Charging 16 pilots reverses its sign against extra redundancy.

**Keep both holdouts sealed.** This CPU study used development data only. No confirmation entry was invoked. Positive risk contrasts favor the proposed receiver. Pairs below give three bits first, then five.

| Gate | Verdict | Development evidence |
| --- | --- | --- |
| C1-G0 | PASS | 12,038 model fit and 3,006 calibration rows. Zero shared normalized keys. 1,038 ledger rows. |
| C1-G1 | PASS | Maximum absolute error 9.05e-15. All review values match at six decimals. |
| C1-G2 | FAIL | Interior minus noisy endpoint in pp was -0.17780 / -2.06271. Required at least 10 above each endpoint. |
| C1-G3 | FAIL | Risk reductions vs continuous local were 0.00745 / 0.00902. Both miss 0.010. |
| C1-G4 | FAIL | Matched gains against the strongest blind receiver were 0.00119 / 0.00267 at L = 50. |
| C1-G5 | FAIL | At M = 16, L = 50, even unconstrained repetition lost to reallocation at both budgets. |
| C1-G6 | FAIL | Both soft interfaces fail the hump and continuous-local criteria. The best achieved JSCC repeats the sign. |
| C1-G7 | FAIL | Overall speech humps were −4.22 / −5.47 pp. All four speakers had positive blind contrasts. |
| C1-G8 | PASS | Both matched priors pass the point criteria. Natural-prior gain bounds include zero. Mismatch fails. |

## Verification and equivalence

The three permitted R3 files contain aggregate tables and no task mapping. For new fits I assigned sorted ID intents alternating binary labels and used digit parity. These are explicit R4 choices. The R3 comparison below replays archived sufficient statistics separately. Differences between studies cannot be attributed solely to stronger receivers.

The 16 local bins split calibrated logit margins on each side of zero. Binary local sees just the sign. Verification costs 0.35 on the balanced task, selected on calibration. Each calibration search chose p* = 0.48, the only eligible repetition state at either budget. Both interior peaks were fixed at 0.44. Gain intervals below use paired 10,000-resample unit bootstraps. Hump entries compare 0.44 against 0.48 and 0.02, in pp. Brackets after risk gains give simultaneous one-sided lower limits.

| Code | n | Hump vs endpoints | Immediate pp [90% CI] | Gain vs binary | Gain vs continuous |
| --- | --- | --- | --- | --- | --- |
| rep | 3 | -0.18 / 39.63 | 0.113 [-0.020, 0.246] | 0.02233 [0.00804] | 0.00745 [0.00250] |
| scalar | 3 | 0.62 / 39.77 | 0.114 [-0.020, 0.246] | 0.02233 [0.00805] | 0.00745 [0.00250] |
| jscc | 3 | -0.18 / 39.63 | 0.113 [-0.020, 0.246] | 0.02233 [0.00804] | 0.00745 [0.00250] |
| rep | 5 | -2.06 / 37.93 | 0.208 [0.003, 0.410] | 0.02391 [0.00978] | 0.00902 [0.00365] |
| scalar | 5 | -1.85 / 37.18 | 0.198 [-0.009, 0.400] | 0.02415 [0.01018] | 0.00927 [0.00369] |
| jscc | 5 | -2.06 / 37.93 | 0.208 [0.003, 0.410] | 0.02391 [0.00978] | 0.00902 [0.00365] |

The local controls have identical immediate predictions here. Both nominal TOSTs pass. The five-bit result does not survive the supplementary 12-way Bonferroni correction. See [TOST](tost.csv), [selection](selection.csv), [endpoint bounds](core.csv) and [state tables](by_state.csv).

The remote word model reached 90.27% and the intent verifier 94.87%. Local accuracy rose from 61.40% to 70.90%, 81.50% and 90.20% across the four capacities. Full word and character features leave a 0.067 pp gap. At that first tested capacity with no positive communication gain, mixture risk increases by 0.00034 / 0.00045. The sweep cannot identify a finer crossover. See [capacity](capacity.csv).

## Causal CSI boundary

For a repeated decision the unanimous probability is independent of that decision. The two disjoint unanimous events give u = (1−p)ⁿ + pⁿ. Thus k unanimous observations in t past packets weight each prior by uᵏ(1−u)ᵗ⁻ᵏ. Exact binomial history averaging reproduces the [R3 counterexample](attack.csv), including incremental 16-pilot gains of 0.000780 / 0.000625.

For any encoder, the marginal word likelihood averages W(r | f(x),p) over calibration bins x. FullObs uses the joint likelihood of the received word and local bin, summing out V unless a call actually returns it. The receiver mixes current action costs against the prior from past packets, observes the selected action's response, then updates. Pilots initialize that prior by binomial likelihood. No feedback or future packet is used.

The table compares exact CSI against the same repetition code with FullObs. It reports unconstrained gains and simultaneous lower limits from [the supplementary grid](grid_intervals.csv). The primary gate also requires common call volume and all competing codes.

| L | 3-bit gain | Lower | 5-bit gain | Lower |
| --- | --- | --- | --- | --- |
| 1 | 0.013162 | 0.007782 | 0.010817 | 0.006241 |
| 10 | 0.011521 | 0.006923 | 0.007436 | 0.003127 |
| 50 | 0.004738 | 0.000871 | 0.004424 | 0.001029 |
| 200 | 0.002186 | -0.000002 | 0.002602 | -0.000560 |

At L = 50, matched G4 lower limits against the strongest competitors were −0.00290 and −0.00098. The calibration knapsack randomizes at tied benefits. For actual paired causal matching a common calibration call target sets integer block quotas with cumulative rounding. Decisions are forced only at exhaustion or when all remaining slots are needed. This feasible schedule has no optimality guarantee.

### Charged pilots

Each entry is blind risk minus pilot risk for repetition on shuffled traffic. Reallocation spends nL + M uses in both arms. Deduction holds total uses at nL. A dash means pilots alone exceed the budget.

| L | M | Reallocate 3 | Reallocate 5 | Deduct 3 | Deduct 5 |
| --- | --- | --- | --- | --- | --- |
| 1 | 8 | -0.041217 | -0.028762 | — | — |
| 1 | 16 | -0.056436 | -0.042864 | — | — |
| 1 | 32 | -0.074836 | -0.056083 | — | — |
| 10 | 8 | -0.005210 | -0.002814 | -0.012479 | -0.006786 |
| 10 | 16 | -0.011329 | -0.005788 | -0.023360 | -0.013507 |
| 10 | 32 | -0.018779 | -0.011193 | — | -0.036143 |
| 50 | 8 | -0.001862 | -0.000350 | -0.001981 | -0.001864 |
| 50 | 16 | -0.002048 | -0.000917 | -0.004095 | -0.003681 |
| 50 | 32 | -0.003029 | -0.002560 | -0.010817 | -0.006076 |
| 200 | 8 | -0.000152 | -0.000350 | -0.001140 | -0.000545 |
| 200 | 16 | 0.000321 | -0.000519 | -0.001783 | -0.000645 |
| 200 | 32 | -0.000521 | 0.000074 | -0.002574 | -0.001898 |

The prespecified cell uses 166 / 266 bits. Before matching calls, pilot risk was 0.24644 / 0.22615 versus 0.24439 / 0.22523 after reallocation. With matched calls, primary gains against the strongest blind alternatives were −0.00295 / −0.00114. See [all codes and schedules](pilot_grid.csv), [primary intervals](paired_csi.csv) and [block metrics](blocks.csv).

In the full 3,100-packet stress stream, adjacent intent sharing rose from 0.77% shuffled to 95.16% raw. At L = 50, repetition FullObs channel MSE rose from 0.004734 to 0.004843 and 0.003027 to 0.003144. This is slight degradation on one ordering. It does not establish spurious change detection. [Traffic diagnostics](traffic.csv) include OOS packets. Balanced risks use the 3,000 ID packets in their relative file order or frozen permutation.

At equal AWGN energy n with continuous observations, the L = 50 exact-CSI risks were 0.22778 / 0.20825 for BPSK and 0.23840 / 0.21833 for continuous amplitude. The corresponding FullObs risks were 0.22786 / 0.20835 and 0.23826 / 0.21843. The analog signal has higher peak power. See [boundary](boundary.csv) and [resource accounting](resources.csv).

## Speech and OOS

Each LOSO fold uses 1,200 fitting and 300 calibration utterances across three speakers. The remaining 500 are evaluated once. Hump is the smaller endpoint contrast. Local gain uses continuous margins. Blind gain pairs simulated FullObs and exact CSI at L = 50. Conditional accuracy averages verifier correctness over actual deferred mass.

| Speaker | n | Hump pp | Local gain | Blind gain | Deferred accuracy |
| --- | --- | --- | --- | --- | --- |
| george | 3 | -7.71 | 0.13073 | 0.01060 | 81.74% |
| jackson | 3 | -10.15 | 0.14827 | 0.00437 | 79.62% |
| lucas | 3 | 2.38 | -0.06221 | 0.00454 | 59.67% |
| nicolas | 3 | -1.40 | 0.17051 | 0.01119 | 77.72% |
| overall | 3 | -4.22 | 0.09683 | 0.00768 | 74.89% |
| george | 5 | -8.72 | 0.14888 | 0.00124 | 81.70% |
| jackson | 5 | -12.23 | 0.16554 | 0.00064 | 79.69% |
| lucas | 5 | 3.95 | -0.05432 | 0.00439 | 59.61% |
| nicolas | 5 | -4.89 | 0.19440 | 0.00824 | 77.75% |
| overall | 5 | -5.47 | 0.11363 | 0.00363 | 75.00% |

Lucas loses to local deferral at both budgets. Four speaker clusters give weak population evidence. See [fold metrics](speech.csv).

OOS false acceptance costs 1 and false rejection 0.1. Only 20 calibration positives were available. Class-conditional counts shrink toward independent marginals with 20 pseudo-observations. Before opening development text, calibration fixed c = 0.03997363 inside (0, 1/11). The mismatch row keeps the natural policy fixed at 15% prevalence. The comparator is the lowest-risk nonverifying candidate. FAR denotes false acceptance among OOS units.

| Prior | n | Calls % | Gain [lower] | FAR % | Baseline FAR % |
| --- | --- | --- | --- | --- | --- |
| natural | 3 | 16.34 | 0.00067 [-0.00163] | 56.21 | 72.18 |
| operational | 3 | 65.23 | 0.01371 [0.00172] | 19.57 | 35.02 |
| mismatch | 3 | 20.20 | -0.01094 [-0.02833] | 56.21 | 36.00 |
| natural | 5 | 15.13 | 0.00059 [-0.00164] | 55.99 | 69.66 |
| operational | 5 | 60.94 | 0.01408 [0.00230] | 20.74 | 37.02 |
| mismatch | 5 | 19.17 | -0.01004 [-0.02845] | 55.99 | 36.00 |

The [OOS intervals](oos.csv) show that natural-prior improvements are fragile. The char-128 novelty SVM hit 1,000 iterations. A calibration-only convergence diagnostic took 2,729 iterations and changed one threshold decision. All reported policies retain the original fit.

## Release and reproducibility

[Prospective power](power.csv) fell below 80% for 12 of 342 contrasts under the registered alternatives. The projections use development variance, N = 5,493 for text and two independent speaker clusters for 1,000 speech units. Only 15 blocks are available at L = 200 in balanced development. Training and calibration variability are outside the conditional intervals.

The training file has 27 duplicate keys and 15,017 normalized groups. The manifest supports zero external overlap. Independent signed holdout attestation remains outstanding. The guard recorded 6,000 denied parent-directory metadata checks during WAV path resolution and zero prohibited file attempts. No holdout data were accessed.

[Protocol](protocol.json) · [Methods and raw schema](METHODS.md) · [Verification](verification.json) · [Lock](dev_lock.json) · [Access log](audit_access.json)
