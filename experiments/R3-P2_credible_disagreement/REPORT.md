# R3-P2 · Credible disagreement · dev

**KILL** with the real verifier on balanced routing. Cost 0.22, p* = 0.44, calibration peaks [0.38, 0.38] for three and five uses.

| Gate | 3 bits | 5 bits | Joint |
|---|---|---|---|
| G1 | PASS | PASS | PASS |
| G2 | PASS | PASS | PASS |
| G3 | FAIL | FAIL | FAIL |
| G4 | PASS | PASS | PASS |
| G5 | PASS | PASS | PASS |

## Primary paired estimates

Positive differences favor the channel-aware policy. Hump differences are percentage points. Risk differences are absolute. Brackets give 95% paired bootstrap intervals.

| Bits | Peak minus .48 (pp) | Peak minus .02 (pp) | Local gain at p* | Blind gain, mixture | Matched gain, mixture |
|---|---|---|---|---|---|
| 3 | 33.053026 [32.549319, 33.558240] | 38.208958 [37.758985, 38.659638] | 0.002628 [-0.002769, 0.008246] | 0.005007 [0.003220, 0.006794] | 0.011231 [0.008045, 0.014439] |
| 5 | 26.314691 [25.687051, 26.932282] | 36.234231 [35.630814, 36.850520] | 0.007923 [0.002087, 0.013770] | 0.005172 [0.003052, 0.007251] | 0.008680 [0.007510, 0.009879] |

| Bits | Immediate gain (pp) | 90% CI (pp) | Lower p | Upper p | TOST |
|---|---|---|---|---|---|
| 3 | 0.00000000 | [0.0, 0.0] | 0.00000000 | 0.00000000 | PASS |
| 5 | 0.00000000 | [0.0, 0.0] | 0.00000000 | 0.00000000 | PASS |

## What failed

At the single locked operating point, the unverified receiver made exactly the local decision for every possible received word under both codes. The 90% intervals collapse to zero. Verification helped too little to meet G3. The three-bit risk reduction of 0.00262800 also has a 95% interval spanning zero. The five-bit reduction of 0.00792339 has a positive interval but misses the 0.010 point threshold. **Phase 5 is blocked. No confirmation data were opened.**

The real-verifier peaks were 38.807110% and 36.273310% at p = 0.38. That state cannot replace p* = 0.44. Its five-bit immediate gain on calibration was 0.669576 percentage points, beyond the equivalence margin. G4 passed narrowly at equal cost, with gains of 0.00500709 and 0.00517177. The lower bounds clear zero, as required. They do not clear 0.005. The state-aware advantage is a mixture result. It includes ties and individual states where the blind policy does better.

G5 asks for the hump and positive point gains with the real verifier through five bits. Both codes improved over local at p* and over both blind policies in the mixture. The three-bit local gain is uncertain. G5 would fail under a stronger requirement of strictly positive lower bounds for every comparison. G3 remains decisive under either reading.

## Intervention and secondary results

**H1 failed with a fixed decoder.** Keeping the original lookup tables, X, V, received-word distribution and price fixed, the first nine characters reduced local accuracy from 81.1667% to 56.4000%. Verification still peaked at 47.3636% and 46.7668% for three and five bits. See `masked_fixed`. With the same Bayes rule and new calibration likelihoods for the masked L, the curves in `masked` both start at 100% and fall to zero with a final plateau. The collapse depends on updating the receiver's beliefs. These comparisons do not establish a unique alternative mechanism.

**Speech did not replicate the 10-point hump.** The largest observed verification rates were 7.9632% at .20 and 5.7887% at .38, with zero at both endpoints. Inference below uses the locked .38 for both codes. At p* both point gains over local were negative, despite positive mixture gains over blind. The acoustic models fell short of the intended accuracy ranges, particularly V at 84.00% with 18.9024% error on clean L/X disagreements. This limits the cross-modality inference. Only four held-out speakers contribute and their training folds overlap. The speaker bootstrap is descriptive.

**OOS was degenerate and unsafe.** With Y = 1 for OOS, false acceptance costs 1 and false rejection costs 0.1. This assumed tenfold severity ratio uses false acceptance as the unit. The highest possible Bayes prediction loss is 1/11, below the fixed 0.22 price even for an oracle. Verification is structurally excluded. All fitted action policies accepted all 100 OOS utterances and all 3,000 ID utterances. The apparent 0.03225806 risk therefore hides a 100% OOS false acceptance rate. The empirical prior was 30/4,529 in calibration and 100/3,100 (3.23%) on dev. The specified confirmation prior is 1,000/5,500 (18.18%), unobserved here. No prior correction or tuning on dev was applied. This task offers no evidence for a verification benefit at this price.

## Design choices frozen before dev scoring

- The seed-42 intent-stratified split uses 10,566 training and 4,529 calibration rows. The balanced route groups 75 intent names about finance, work, vehicles and travel against the 75 other ID intents. The explicit list in `dev_lock.json` defines the split. There are 1,500 dev examples per route. No OOS rows enter the balanced classifiers or likelihoods.
- Calibration pilots measured character hash widths 96, 128, 160 and 256, prefix lengths 3, 5, 7 and 9, and word vocabulary sizes 150 to 1,600 plus unrestricted word unigrams/bigrams. The final local model is a 128-bin character-bigram linear SVM. X uses 200 word unigrams with TF-IDF and a linear SVM. These budgets place calibration accuracies at 80.17% and 93.89%. V combines word unigrams/bigrams and character 3–5 grams in a multiclass intent SVM and routes its top intent. V exceeded the approximate target band and made 43 dev errors, including 9 on 549 disagreements. It is genuinely imperfect. OOS uses three corresponding intent-score views and class-balanced linear rejection SVMs on maximum score, margin and dispersion fitted within model_train.
- Each speech fold excludes one of george, jackson, lucas and nicolas. Inner leave-one-speaker-out predictions on the remaining three supply its joint table. The outer models train on all three and map predicted digits to the two halves. An initial within-speaker split pilot gave 96–100% calibration accuracy and did not represent speaker transfer. Nested speaker separation replaced it before scoring. L uses 1 kHz low-pass log spectra. X uses clean pre-emphasized spectra, and V combines full-band spectra, cepstra, temporal gradients and centered features. Each uses standardized temporal summaries and an RBF SVM. The separate four-speaker fit and its out-of-fold table are reserved for the guarded path.
- The shared cost is the larger conditional local-only benefit of invoking V over the two L values on balanced calibration, plus 0.025, rounded to cents and clipped to [0.10, 0.35]. This places verification just above local-only value. Among interior states with absolute calibration accuracy gains under 0.005 on both codes, maximize the smaller local risk gain. Only .44 qualified. G2 uses each code's separate calibration peak. All tasks use the common price and primary reference states.
- For each L and received word, sum the empirical joint probabilities times the BSC word likelihood over X. Minimize the two conditional prediction losses and verify when that minimum exceeds the conditional loss of returning V plus c. Verification returns V directly. Oracle rows replace V error by zero and refit actions at the same c. Observed Y, X and V never enter the receiver's pre-verification action. The exact expectation sums all 8 or 32 words. No channel samples are drawn.
- Local-Only minimizes loss including verification from L alone. Local-Unverified disables verification for the accuracy contrast. State-Blind averages likelihoods over seven equiprobable states before optimizing, retaining all soft word information. Blind-Matched ranks the same cells by prediction loss minus conditional V loss and randomizes at the boundary to exactly match aware calibration volume. On dev the rates can drift. Hard-Majority-Naive retains p but only the majority bit. Temp-Calibrated-Confidence scales the blind posterior using five-fold calibration log loss and applies the unconditional verifier loss. Its primary decisions coincided with State-Blind.
- Paired inference uses 10,000 seed-42 percentile bootstrap draws on utterances after exact integration. Mixtures first average states within utterance. Speech additionally resamples speaker means. The paired t TOST compares the mean unverified accuracy gain with ±0.005 at one-sided alpha 0.05. A zero variance contrast uses the limiting 90% interval and limiting tail probabilities. CIs condition on the fitted models and policies. Gate thresholds apply to point estimates with the separate positive-lower-bound requirements in G2–G4.

### Primary verification budgets

| Bits | Common calibration rate | Aware dev rate | Blind-Matched dev rate |
|---|---|---|---|
| 3 | 0.18300111 | 0.17968135 | 0.17648315 |
| 5 | 0.16051961 | 0.15764852 | 0.15621212 |

## A · Exact audit

Integer rational count enumeration vs full floating-point word enumeration, maximum absolute discrepancy 2.22e-16. Uniform Y, independent L and X given Y with accuracies .8 and .96. Cost .25 plus constant verifier error. The distance audit uses all 64 ordered pairs and the uniform three-state prior.

| Bits | p | s3 | s2 | Unverified error | Verify | Risk |
|---|---|---|---|---|---|---|
| 3 | 0.48 | 0.554965605096 | 0.518400000000 | 0.200000000000 | 0.000000000000 | 0.200000000000 |
| 3 | 0.38 | 0.787823192360 | 0.610400000000 | 0.200000000000 | 0.402547712000 | 0.168152832000 |
| 3 | 0.02 | 0.959992180195 | 0.941600000000 | 0.041089280000 | 0.000000000000 | 0.041089280000 |
| 5 | 0.48 | — | — | 0.200000000000 | 0.028289358234 | 0.199568578970 |
| 5 | 0.38 | — | — | 0.191363747456 | 0.380486866842 | 0.155284005658 |
| 5 | 0.02 | — | — | 0.040071409664 | 0.000000000000 | 0.040071409664 |

| Distance | Aware | Blind | Aware − blind |
|---|---|---|---|
| 0 | 0.200000000000 | 0.200000000000 | 0.000000000000 |
| 1 | 0.148253333333 | 0.157701738667 | -0.009448405333 |
| 2 | 0.140406666667 | 0.150040000000 | -0.009633333333 |
| 3 | 0.136414037333 | 0.149293077333 | -0.012879040000 |

| Residual % at .38, 3 bits | Verify | Risk |
|---|---|---|
| 0 | 0.402547712000 | 0.168152832000 |
| 2 | 0.402547712000 | 0.176203786240 |
| 5 | 0.095966144000 | 0.182591891200 |
| 10 | 0.095966144000 | 0.187390198400 |

## B and C · Real models

| Split | Task | N | L accuracy | X accuracy | V accuracy | L ≠ X count | V error given L ≠ X |
|---|---|---|---|---|---|---|---|
| calibration | balanced | 4499 | 0.80173372 | 0.93887531 | 0.99133141 | 877 | 0.01026226 |
| calibration | masked | 4499 | 0.55345632 | 0.93887531 | 0.99133141 | 1948 | 0.00975359 |
| calibration | oos | 4529 | 0.77191433 | 0.86729962 | 0.90836829 | 870 | 0.15517241 |
| calibration | speech_george | 1500 | 0.74600000 | 0.84066667 | 0.81266667 | 440 | 0.33181818 |
| calibration | speech_jackson | 1500 | 0.70133333 | 0.72466667 | 0.73533333 | 495 | 0.40808081 |
| calibration | speech_lucas | 1500 | 0.70466667 | 0.66066667 | 0.68333333 | 452 | 0.42920354 |
| calibration | speech_nicolas | 1500 | 0.66933333 | 0.77466667 | 0.82666667 | 492 | 0.21138211 |
| calibration | speech_all | 2000 | 0.71050000 | 0.81750000 | 0.84000000 | 492 | 0.18902439 |
| evaluation | balanced | 3000 | 0.81166667 | 0.93000000 | 0.98566667 | 549 | 0.01639344 |
| evaluation | masked | 3000 | 0.56400000 | 0.93000000 | 0.98566667 | 1276 | 0.01567398 |
| evaluation | masked_fixed | 3000 | 0.56400000 | 0.93000000 | 0.98566667 | 1276 | 0.01567398 |
| evaluation | oos | 3100 | 0.72419355 | 0.82032258 | 0.86258065 | 676 | 0.19822485 |
| evaluation | speech | 2000 | 0.71050000 | 0.81750000 | 0.84000000 | 492 | 0.18902439 |

## Real and oracle curves

Rates, errors and risks are fractions. Immediate gain is the reduction in unverified error relative to Local-Unverified. Local gain uses Local-Only including optimal verification. Blind and matched gains subtract aware risk from the respective baseline risk.

### balanced

**3 bits**

| p | Verify | Error | Risk | Oracle verify | Oracle risk | Immediate gain | Local gain | Blind gain | Matched gain |
|---|---|---|---|---|---|---|---|---|---|
| 0.48 | 0.05754084 | 0.17675870 | 0.18941768 | 0.11608493 | 0.18852145 | 0.00000000 | -0.00108435 | 0.01409542 | 0.00501595 |
| 0.44 | 0.27100000 | 0.12608533 | 0.18570533 | 0.44321389 | 0.18155254 | 0.00000000 | 0.00262800 | 0.00226747 | -0.00127188 |
| 0.38 | 0.38807110 | 0.07991266 | 0.16528830 | 0.38807110 | 0.15959284 | 0.00000000 | 0.02304503 | 0.00000000 | 0.00439478 |
| 0.3 | 0.31994400 | 0.06687467 | 0.13726235 | 0.31994400 | 0.13246235 | 0.02056333 | 0.05107099 | 0.00000000 | 0.01316223 |
| 0.2 | 0.14870400 | 0.07444800 | 0.10716288 | 0.14870400 | 0.10492288 | 0.05465333 | 0.08117045 | 0.00088837 | 0.01972149 |
| 0.1 | 0.06652800 | 0.06621600 | 0.08085216 | 0.06652800 | 0.07981716 | 0.09425333 | 0.10748117 | 0.00737728 | 0.02292357 |
| 0.02 | 0.00598153 | 0.06949846 | 0.07081439 | 0.00598153 | 0.07071247 | 0.11731509 | 0.11751894 | 0.01042108 | 0.01466958 |

| Uniform mixture | Verify | Error | Risk | Oracle verify | Oracle error | Oracle risk |
|---|---|---|---|---|---|---|
| Local-Only | 0.00000000 | 0.18833333 | 0.18833333 | 0.00000000 | 0.18833333 | 0.18833333 |
| Unverified-Bayes | 0.00000000 | 0.14736403 | 0.14736403 | 0.00000000 | 0.14736403 | 0.14736403 |
| State-Blind | 0.32366540 | 0.06758686 | 0.13879325 | 0.32366540 | 0.06273794 | 0.13394433 |
| Blind-Matched | 0.17648315 | 0.10619068 | 0.14501698 | 0.20810357 | 0.09494196 | 0.14072475 |
| Hard-Majority-Naive | 0.21490224 | 0.08789305 | 0.13517154 | 0.21490224 | 0.08467270 | 0.13195119 |
| Temp-Calibrated-Confidence | 0.32366540 | 0.06758686 | 0.13879325 | 0.32366540 | 0.06273794 | 0.13394433 |
| Channel-Aware | 0.17968135 | 0.09425626 | 0.13378616 | 0.21264678 | 0.08430081 | 0.13108310 |
| Local-Unverified | 0.00000000 | 0.18833333 | 0.18833333 | 0.00000000 | 0.18833333 | 0.18833333 |

**5 bits**

| p | Verify | Error | Risk | Oracle verify | Oracle risk | Immediate gain | Local gain | Blind gain | Matched gain |
|---|---|---|---|---|---|---|---|---|---|
| 0.48 | 0.09958619 | 0.16760286 | 0.18951182 | 0.17264921 | 0.18799048 | 0.00000000 | -0.00117849 | 0.01932729 | 0.02070993 |
| 0.44 | 0.28791176 | 0.11706936 | 0.18040995 | 0.42935676 | 0.17603417 | 0.00000000 | 0.00792339 | 0.00631111 | 0.00877846 |
| 0.38 | 0.36273310 | 0.07506354 | 0.15486482 | 0.36273310 | 0.14950240 | 0.00496430 | 0.03346851 | 0.00158060 | 0.00657471 |
| 0.3 | 0.25365060 | 0.06725000 | 0.12305313 | 0.25365060 | 0.11922588 | 0.03967753 | 0.06528020 | -0.00030460 | 0.00751789 |
| 0.2 | 0.07930880 | 0.07448213 | 0.09193007 | 0.07930880 | 0.09073540 | 0.08226080 | 0.09640326 | 0.00139779 | 0.00884969 |
| 0.1 | 0.01995840 | 0.06900240 | 0.07339325 | 0.01995840 | 0.07308275 | 0.11097173 | 0.11494009 | 0.00472224 | 0.00708939 |
| 0.02 | 0.00039079 | 0.06996746 | 0.07005343 | 0.00039079 | 0.07004678 | 0.11826658 | 0.11827990 | 0.00316797 | 0.00124074 |

| Uniform mixture | Verify | Error | Risk | Oracle verify | Oracle error | Oracle risk |
|---|---|---|---|---|---|---|
| Local-Only | 0.00000000 | 0.18833333 | 0.18833333 | 0.00000000 | 0.18833333 | 0.18833333 |
| Unverified-Bayes | 0.00000000 | 0.13745606 | 0.13745606 | 0.00000000 | 0.13745606 | 0.13745606 |
| State-Blind | 0.27628064 | 0.07056381 | 0.13134555 | 0.27628064 | 0.06640162 | 0.12718336 |
| Blind-Matched | 0.15621212 | 0.10048723 | 0.13485390 | 0.18642562 | 0.09042389 | 0.13143752 |
| Hard-Majority-Naive | 0.18545770 | 0.08668386 | 0.12748455 | 0.21914574 | 0.07706507 | 0.12527714 |
| Temp-Calibrated-Confidence | 0.27628064 | 0.07056381 | 0.13134555 | 0.27628064 | 0.06640162 | 0.12718336 |
| Channel-Aware | 0.15764852 | 0.09149111 | 0.12617378 | 0.18829252 | 0.08237820 | 0.12380255 |
| Local-Unverified | 0.00000000 | 0.18833333 | 0.18833333 | 0.00000000 | 0.18833333 | 0.18833333 |

### masked

**3 bits**

| p | Verify | Error | Risk | Oracle verify | Oracle risk | Immediate gain | Local gain | Blind gain | Matched gain |
|---|---|---|---|---|---|---|---|---|---|
| 0.48 | 1.00000000 | 0.01433333 | 0.23433333 | 1.00000000 | 0.22000000 | 0.00248721 | 0.00000000 | 0.05901507 | 0.05421330 |
| 0.44 | 0.97335023 | 0.01952215 | 0.23365921 | 0.97335023 | 0.21970200 | 0.03081702 | 0.00067413 | 0.03436062 | 0.03131801 |
| 0.38 | 0.83970195 | 0.04346392 | 0.22819835 | 0.83970195 | 0.21605801 | 0.09698797 | 0.00613498 | 0.00565485 | 0.00518038 |
| 0.3 | 0.56460600 | 0.06986800 | 0.19408132 | 0.56460600 | 0.18595432 | 0.18024000 | 0.04025201 | 0.00000000 | 0.00247073 |
| 0.2 | 0.21849600 | 0.10004800 | 0.14811712 | 0.42726400 | 0.14454208 | 0.27656000 | 0.08621621 | 0.00263296 | 0.00727126 |
| 0.1 | 0.00000000 | 0.09408000 | 0.09408000 | 0.01819800 | 0.09323256 | 0.34192000 | 0.14025333 | 0.01665756 | 0.02081677 |
| 0.02 | 0.00000000 | 0.07101824 | 0.07101824 | 0.00000000 | 0.07101824 | 0.36498176 | 0.16331509 | 0.00738138 | 0.00855723 |

| Uniform mixture | Verify | Error | Risk | Oracle verify | Oracle error | Oracle risk |
|---|---|---|---|---|---|---|
| Local-Only | 1.00000000 | 0.01433333 | 0.23433333 | 1.00000000 | 0.00000000 | 0.22000000 |
| Unverified-Bayes | 0.00000000 | 0.25114372 | 0.25114372 | 0.00000000 | 0.25114372 | 0.25114372 |
| State-Blind | 0.46673300 | 0.08720303 | 0.18988429 | 0.51908571 | 0.06888174 | 0.18308059 |
| Blind-Matched | 0.51520236 | 0.07712909 | 0.19047361 | 0.55136931 | 0.06097845 | 0.18227970 |
| Hard-Majority-Naive | 0.55090995 | 0.05705025 | 0.17825044 | 0.55090995 | 0.04903327 | 0.17023346 |
| Temp-Calibrated-Confidence | 0.46673300 | 0.08720303 | 0.18988429 | 0.51908571 | 0.06888174 | 0.18308059 |
| Channel-Aware | 0.51373631 | 0.05890481 | 0.17192680 | 0.54616003 | 0.04420297 | 0.16435817 |
| Local-Unverified | 0.00000000 | 0.43600000 | 0.43600000 | 0.00000000 | 0.43600000 | 0.43600000 |

**5 bits**

| p | Verify | Error | Risk | Oracle verify | Oracle risk | Immediate gain | Local gain | Blind gain | Matched gain |
|---|---|---|---|---|---|---|---|---|---|
| 0.48 | 1.00000000 | 0.01433333 | 0.23433333 | 1.00000000 | 0.22000000 | 0.00546938 | 0.00000000 | 0.06787408 | 0.04972126 |
| 0.44 | 0.95943707 | 0.02181481 | 0.23289097 | 0.95943707 | 0.21912194 | 0.04691656 | 0.00144237 | 0.03379602 | 0.02292227 |
| 0.38 | 0.71163210 | 0.06100427 | 0.21756334 | 0.71163210 | 0.20724004 | 0.12939175 | 0.01677000 | 0.00262849 | 0.00114088 |
| 0.3 | 0.39522420 | 0.08012440 | 0.16707372 | 0.39522420 | 0.16138482 | 0.22575120 | 0.06725961 | 0.00229811 | 0.01001782 |
| 0.2 | 0.11653120 | 0.08813547 | 0.11377233 | 0.22787413 | 0.11186564 | 0.31618880 | 0.12056100 | 0.00685218 | 0.02019135 |
| 0.1 | 0.00000000 | 0.07736160 | 0.07736160 | 0.00545940 | 0.07710737 | 0.35863840 | 0.15697173 | 0.00898207 | 0.02049042 |
| 0.02 | 0.00000000 | 0.07006675 | 0.07006675 | 0.00000000 | 0.07006675 | 0.36593325 | 0.16426658 | 0.00131781 | 0.00457576 |

| Uniform mixture | Verify | Error | Risk | Oracle verify | Oracle error | Oracle risk |
|---|---|---|---|---|---|---|
| Local-Only | 1.00000000 | 0.01433333 | 0.23433333 | 1.00000000 | 0.00000000 | 0.22000000 |
| Unverified-Bayes | 0.00000000 | 0.22910152 | 0.22910152 | 0.00000000 | 0.22910152 | 0.22910152 |
| State-Blind | 0.38901567 | 0.09110381 | 0.17668726 | 0.38901567 | 0.08533870 | 0.17092215 |
| Blind-Matched | 0.45637819 | 0.07704277 | 0.17744597 | 0.47270177 | 0.06671682 | 0.17071121 |
| Hard-Majority-Naive | 0.42377504 | 0.07357325 | 0.16680376 | 0.42377504 | 0.06740404 | 0.16063455 |
| Temp-Calibrated-Confidence | 0.38901567 | 0.09110381 | 0.17668726 | 0.38901567 | 0.08533870 | 0.17092215 |
| Channel-Aware | 0.45468922 | 0.05897723 | 0.15900886 | 0.47137527 | 0.04869552 | 0.15239808 |
| Local-Unverified | 0.00000000 | 0.43600000 | 0.43600000 | 0.00000000 | 0.43600000 | 0.43600000 |

### masked_fixed

**3 bits**

| p | Verify | Error | Risk | Oracle verify | Oracle risk | Immediate gain | Local gain | Blind gain | Matched gain |
|---|---|---|---|---|---|---|---|---|---|
| 0.48 | 0.02211618 | 0.42815228 | 0.43301784 | 0.12335881 | 0.40304449 | 0.00000000 | 0.00298216 | -0.10952054 | -0.03240273 |
| 0.44 | 0.18871706 | 0.34180023 | 0.38331799 | 0.48662451 | 0.29323090 | 0.00000000 | 0.05268201 | -0.08300999 | 0.00352949 |
| 0.38 | 0.47363610 | 0.16225815 | 0.26645810 | 0.47363610 | 0.25946797 | 0.00000000 | 0.16954190 | 0.00000000 | 0.09767743 |
| 0.3 | 0.45758933 | 0.12396800 | 0.22463765 | 0.45758933 | 0.21775499 | 0.11220000 | 0.21136235 | 0.00000000 | 0.10480884 |
| 0.2 | 0.21849600 | 0.10004800 | 0.14811712 | 0.21849600 | 0.14482112 | 0.18344000 | 0.28788288 | 0.03293163 | 0.12968590 |
| 0.1 | 0.11887200 | 0.07427100 | 0.10042284 | 0.11887200 | 0.09859584 | 0.34192000 | 0.33557716 | 0.05104772 | 0.11497821 |
| 0.02 | 0.00367774 | 0.07057528 | 0.07138438 | 0.00367774 | 0.07128678 | 0.36498176 | 0.36461562 | 0.06964975 | 0.08522858 |

| Uniform mixture | Verify | Error | Risk | Oracle verify | Oracle error | Oracle risk |
|---|---|---|---|---|---|---|
| Local-Only | 0.00000000 | 0.43600000 | 0.43600000 | 0.00000000 | 0.43600000 | 0.43600000 |
| Unverified-Bayes | 0.00000000 | 0.29277975 | 0.29277975 | 0.00000000 | 0.29277975 | 0.29277975 |
| State-Blind | 0.45846588 | 0.12605957 | 0.22692207 | 0.45846588 | 0.11917104 | 0.22003353 |
| Blind-Matched | 0.23628088 | 0.25242701 | 0.30440880 | 0.24923834 | 0.24284551 | 0.29767795 |
| Hard-Majority-Naive | 0.27453513 | 0.16517433 | 0.22557206 | 0.27453513 | 0.16097749 | 0.22137522 |
| Temp-Calibrated-Confidence | 0.45846588 | 0.12605957 | 0.22692207 | 0.45846588 | 0.11917104 | 0.22003353 |
| Channel-Aware | 0.21187206 | 0.18586756 | 0.23247942 | 0.26889350 | 0.15344373 | 0.21260030 |
| Local-Unverified | 0.00000000 | 0.43600000 | 0.43600000 | 0.00000000 | 0.43600000 | 0.43600000 |

**5 bits**

| p | Verify | Error | Risk | Oracle verify | Oracle risk | Immediate gain | Local gain | Blind gain | Matched gain |
|---|---|---|---|---|---|---|---|---|---|
| 0.48 | 0.05841507 | 0.41058375 | 0.42343506 | 0.18476587 | 0.38557951 | 0.00000000 | 0.01256494 | -0.09727689 | -0.03280057 |
| 0.44 | 0.23867926 | 0.30747111 | 0.35998055 | 0.48336058 | 0.28474643 | 0.00000000 | 0.07601945 | -0.06647497 | 0.00360508 |
| 0.38 | 0.46766794 | 0.14801719 | 0.25090413 | 0.46766794 | 0.24395398 | 0.02961624 | 0.18509587 | -0.00324776 | 0.07100509 |
| 0.3 | 0.37680440 | 0.11025625 | 0.19315322 | 0.37680440 | 0.18746257 | 0.17812320 | 0.24284678 | 0.00115641 | 0.07084276 |
| 0.2 | 0.11653120 | 0.08813547 | 0.11377233 | 0.11653120 | 0.11201446 | 0.26652480 | 0.32222767 | 0.02899085 | 0.07604111 |
| 0.1 | 0.03566160 | 0.07141890 | 0.07926445 | 0.03566160 | 0.07871635 | 0.35863840 | 0.35673555 | 0.02778899 | 0.04140767 |
| 0.02 | 0.00024028 | 0.07003781 | 0.07009067 | 0.00024028 | 0.07008430 | 0.36593325 | 0.36590933 | 0.01409616 | 0.00769744 |

| Uniform mixture | Verify | Error | Risk | Oracle verify | Oracle error | Oracle risk |
|---|---|---|---|---|---|---|
| Local-Only | 0.00000000 | 0.43600000 | 0.43600000 | 0.00000000 | 0.43600000 | 0.43600000 |
| Unverified-Bayes | 0.00000000 | 0.26473773 | 0.26473773 | 0.00000000 | 0.26473773 | 0.26473773 |
| State-Blind | 0.33793902 | 0.12502959 | 0.19937617 | 0.33793902 | 0.11976915 | 0.19411573 |
| Blind-Matched | 0.16839365 | 0.20986754 | 0.24691414 | 0.21097742 | 0.18358189 | 0.22999693 |
| Hard-Majority-Naive | 0.26209969 | 0.15566536 | 0.21332730 | 0.27487028 | 0.14720413 | 0.20767560 |
| Temp-Calibrated-Confidence | 0.33793902 | 0.12502959 | 0.19937617 | 0.33793902 | 0.11976915 | 0.19411573 |
| Channel-Aware | 0.18485711 | 0.17227435 | 0.21294292 | 0.23786170 | 0.14232151 | 0.19465109 |
| Local-Unverified | 0.00000000 | 0.43600000 | 0.43600000 | 0.00000000 | 0.43600000 | 0.43600000 |

### oos

**3 bits**

| p | Verify | Error | Risk | Oracle verify | Oracle risk | Immediate gain | Local gain | Blind gain | Matched gain |
|---|---|---|---|---|---|---|---|---|---|
| 0.48 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
| 0.44 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
| 0.38 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
| 0.3 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
| 0.2 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
| 0.1 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
| 0.02 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |

| Uniform mixture | Verify | Error | Risk | Oracle verify | Oracle error | Oracle risk |
|---|---|---|---|---|---|---|
| Local-Only | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| Unverified-Bayes | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| State-Blind | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| Blind-Matched | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| Hard-Majority-Naive | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| Temp-Calibrated-Confidence | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| Channel-Aware | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| Local-Unverified | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |

**5 bits**

| p | Verify | Error | Risk | Oracle verify | Oracle risk | Immediate gain | Local gain | Blind gain | Matched gain |
|---|---|---|---|---|---|---|---|---|---|
| 0.48 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
| 0.44 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
| 0.38 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
| 0.3 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
| 0.2 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
| 0.1 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |
| 0.02 | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 |

| Uniform mixture | Verify | Error | Risk | Oracle verify | Oracle error | Oracle risk |
|---|---|---|---|---|---|---|
| Local-Only | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| Unverified-Bayes | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| State-Blind | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| Blind-Matched | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| Hard-Majority-Naive | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| Temp-Calibrated-Confidence | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| Channel-Aware | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |
| Local-Unverified | 0.00000000 | 0.03225806 | 0.03225806 | 0.00000000 | 0.03225806 | 0.03225806 |

### speech

**3 bits**

| p | Verify | Error | Risk | Oracle verify | Oracle risk | Immediate gain | Local gain | Blind gain | Matched gain |
|---|---|---|---|---|---|---|---|---|---|
| 0.48 | 0.00000000 | 0.28950000 | 0.28950000 | 0.90409235 | 0.24074960 | 0.00000000 | 0.00000000 | 0.02834056 | 0.01957892 |
| 0.44 | 0.02681235 | 0.28489725 | 0.29079597 | 0.86564288 | 0.24105679 | 0.00000000 | -0.00129597 | 0.01827335 | 0.01143401 |
| 0.38 | 0.04744742 | 0.27684978 | 0.28728821 | 0.77330524 | 0.23782845 | -0.00262114 | 0.00221179 | 0.01001758 | 0.00590155 |
| 0.3 | 0.06262200 | 0.27233500 | 0.28611184 | 0.65321700 | 0.22372274 | 0.00525800 | 0.00338816 | -0.00210188 | -0.00308459 |
| 0.2 | 0.07963200 | 0.25199600 | 0.26951504 | 0.50196400 | 0.20554808 | 0.01235200 | 0.01998496 | 0.00126000 | 0.00296798 |
| 0.1 | 0.02209950 | 0.23877500 | 0.24363689 | 0.45110600 | 0.19100732 | 0.04338100 | 0.04586311 | 0.01707519 | 0.01955946 |
| 0.02 | 0.00000000 | 0.23306271 | 0.23306271 | 0.42147340 | 0.18329008 | 0.05643729 | 0.05643729 | 0.02145873 | 0.02278803 |

| Uniform mixture | Verify | Error | Risk | Oracle verify | Oracle error | Oracle risk |
|---|---|---|---|---|---|---|
| Local-Only | 0.00000000 | 0.28950000 | 0.28950000 | 1.00000000 | 0.00000000 | 0.22000000 |
| Unverified-Bayes | 0.00000000 | 0.27309898 | 0.27309898 | 0.00000000 | 0.27309898 | 0.27309898 |
| State-Blind | 0.04454058 | 0.27509167 | 0.28489060 | 0.69997287 | 0.07404546 | 0.22803949 |
| Blind-Matched | 0.02847975 | 0.27645674 | 0.28272229 | 0.66102003 | 0.07653013 | 0.22195454 |
| Hard-Majority-Naive | 0.05840605 | 0.26277488 | 0.27562421 | 0.64888137 | 0.07649186 | 0.21924576 |
| Temp-Calibrated-Confidence | 0.09184915 | 0.26464952 | 0.28485633 | 0.69997287 | 0.07404546 | 0.22803949 |
| Channel-Aware | 0.03408761 | 0.26391653 | 0.27141581 | 0.65297155 | 0.07394670 | 0.21760044 |
| Local-Unverified | 0.00000000 | 0.28950000 | 0.28950000 | 0.00000000 | 0.28950000 | 0.28950000 |

**5 bits**

| p | Verify | Error | Risk | Oracle verify | Oracle risk | Immediate gain | Local gain | Blind gain | Matched gain |
|---|---|---|---|---|---|---|---|---|---|
| 0.48 | 0.00000000 | 0.28950000 | 0.28950000 | 0.90299338 | 0.24084424 | 0.00000000 | 0.00000000 | 0.01366460 | 0.02049720 |
| 0.44 | 0.04188362 | 0.28190139 | 0.29111579 | 0.83449788 | 0.24003311 | 0.00000000 | -0.00161579 | 0.00434185 | 0.01007062 |
| 0.38 | 0.05788703 | 0.27264721 | 0.28538236 | 0.72450799 | 0.23323546 | -0.00188837 | 0.00411764 | 0.00031282 | 0.00478999 |
| 0.3 | 0.04383540 | 0.26995738 | 0.27960117 | 0.59282772 | 0.21423600 | 0.01120772 | 0.00989883 | -0.00438488 | -0.00089672 |
| 0.2 | 0.04247040 | 0.24603344 | 0.25537693 | 0.46702544 | 0.19587504 | 0.03005216 | 0.03412307 | 0.00949773 | 0.01239683 |
| 0.1 | 0.00662985 | 0.23374922 | 0.23520779 | 0.42936452 | 0.18536451 | 0.05354758 | 0.05429221 | 0.02158263 | 0.02371130 |
| 0.02 | 0.00000000 | 0.23160221 | 0.23160221 | 0.42009632 | 0.18292554 | 0.05789779 | 0.05789779 | 0.02064803 | 0.02124135 |

| Uniform mixture | Verify | Error | Risk | Oracle verify | Oracle error | Oracle risk |
|---|---|---|---|---|---|---|
| Local-Only | 0.00000000 | 0.28950000 | 0.28950000 | 1.00000000 | 0.00000000 | 0.22000000 |
| Unverified-Bayes | 0.00000000 | 0.26795473 | 0.26795473 | 0.00000000 | 0.26795473 | 0.26795473 |
| State-Blind | 0.04781799 | 0.26568704 | 0.27620700 | 0.63152379 | 0.07996927 | 0.21890450 |
| Blind-Matched | 0.02447525 | 0.27455785 | 0.27994240 | 0.62874957 | 0.07871611 | 0.21704102 |
| Hard-Majority-Naive | 0.03592617 | 0.26153807 | 0.26944183 | 0.61544252 | 0.07903986 | 0.21443722 |
| Temp-Calibrated-Confidence | 0.07678251 | 0.26019370 | 0.27708585 | 0.63152379 | 0.07996927 | 0.21890450 |
| Channel-Aware | 0.02752947 | 0.26077012 | 0.26682661 | 0.62447332 | 0.07583214 | 0.21321627 |
| Local-Unverified | 0.00000000 | 0.28950000 | 0.28950000 | 0.00000000 | 0.28950000 | 0.28950000 |

## Speech uncertainty with the real verifier

| Bits | Resampling unit | Peak vs .48 | Peak vs .02 | Local at p* | Blind mixture | Matched mixture |
|---|---|---|---|---|---|---|
| 3 | utterance | 0.047447 [0.044449, 0.050528] | 0.047447 [0.044449, 0.050528] | -0.001296 [-0.002994, 0.000396] | 0.013475 [0.010410, 0.016532] | 0.011306 [0.008963, 0.013687] |
| 3 | speaker | 0.047447 [0.013344, 0.083921] | 0.047447 [0.013344, 0.083921] | -0.001296 [-0.003888, 0.000000] | 0.013475 [0.007711, 0.019239] | 0.011306 [0.005375, 0.016819] |
| 5 | utterance | 0.057887 [0.054113, 0.061622] | 0.057887 [0.054113, 0.061622] | -0.001616 [-0.004206, 0.000976] | 0.009380 [0.006466, 0.012227] | 0.013116 [0.010247, 0.015934] |
| 5 | speaker | 0.057887 [0.015719, 0.104841] | 0.057887 [0.015719, 0.104841] | -0.001616 [-0.004305, 0.000000] | 0.009380 [0.000664, 0.019966] | 0.013116 [0.007796, 0.021276] |

## Reproduction and audit

Use the experiment directory and CPU only. The delivered lock was assembled from separately fitted calibration artifacts. The following commands replay the scored run and verify it.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$py" -u run_experiment.py --mode dev --reuse-lock
"$py" verify_results.py > verification.json
```

For a fresh run with no existing lock, `"$py" run_experiment.py --mode dev` fits, freezes and scores in sequence. A second fit over an existing lock is refused. The open-file audit records the three dev JSON hashes and 2,000 speaker-validated WAV opens with per-file SHA-256 checks. Confirmation requires explicit `--mode confirm --confirm-seal` with the SHA-256 of the lock, intact frozen files and runtime, and all gates passed. It reserves a separate single-use directory before opening any confirmation data. The dev guard check with the correct hash refused on the failed gate.

The CSV contains the exact expected verification probability, final error probability and total risk per unit and condition. For OOS, error is unweighted and risk uses the true-class error cost. The V column always identifies the real model, even on oracle rows. Join matched comparisons by task, unit and code, keeping verifier type fixed. `summary.json` lists state order and metric order. `sanity_check.json` stores correlations in L, X, V order. `frozen/actions.json` includes all decisions and fractional verification probabilities, with axes in the lock. Use the fold named for the evaluation speaker, and the balanced table for masked_fixed. `blind_budget_curve.csv` gives every calibration frontier vertex. Linear interpolation amounts to randomizing within the boundary group. `verify_results.py` replays all unit expectations from words and JSON, checks the two Bayes optima, budget matching, split separation, aggregate scores, TOST intervals and hashes.

Dev lock SHA-256 `865ceacad1449b2d2badf6a6194336e69c538026777ac04610361df2622066c4`. CSV SHA-256 `63db3a8849be93219a883735c2f951731b06fd33b20f32c7e652ffeebc61e387`.
