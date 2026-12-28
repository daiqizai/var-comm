# R4-C3 | Reward curvature under measured service variation

**Development decision — block confirmation.** The prespecified smooth SLA gained 3.363 / 2.473 pp over the forecast-blind portfolio (uniform / skewed). Both miss 5 pp. The same SD traces give 19.300 / 12.940 pp for exact completion. On real BBH programs, a strict threshold alone did little for forecast value. Batching was cheap enough that a blind scheduler usually finished. These results do not establish a general curvature law.

All timing and scores use development data. GPU timing is live. Policy comparisons are model-based paired counterfactuals. The two columns of evidence have different limitations.


| Gate | Decision | Evidence |
|---|---|---|
| C3-G0 | PASS | Toy and independent replay error 1.11e-16. 3521 replay decisions and 2304 live-dispatch prefix pairs checked. |
| C3-G1 | PASS | Frozen queue predictor ran before speculation. Its measured cost is charged on purchase. Channel traffic and reliability interventions are synthetic. |
| C3-G2 | PASS | Five sessions of 200 episodes per task, with actual mixed transitions, repairs and synchronized terminal work. |
| C3-G3 | FAIL | Uniform / skewed upper limits 0.782 / 0.725 pp exceed 0.5 pp. Equivalence is unproven. |
| C3-G4 | FAIL | SLA gains 3.363 / 2.473 pp. Positive lower limits do not meet the effect-size requirement. |
| C3-G5 | FAIL | Full-state gains 0.000 / 0.000 pp and arithmetic gains 0.050 / 0.000 pp. |
| C3-G6 | FAIL | At +1% both SLA gains fall below 3 pp. BBH also fails. |
| C3-G7 | FAIL | At q=.75 and 70% early, uniform SLA has zero gain. Positive gain is required in both orientations. |
| C3-G8 | FAIL | 445.76 GPU-s used. Runtime fits both hard caps. The planner changed after the live collection, and the fresh scoring pass was separate. A single fully frozen confirmation rehearsal remains unverified. |

## Live execution
A800 physical GPU 1 only. Both GPU processes checked at least 30 GiB free before allocation. The first saw 60464 MiB and the second 60464 MiB. Model loading, warmup and session pauses are included in 356.094 s. Fresh dev renderer and DINO scoring took 89.663 s. Together they used 7.429 GPU-min. CPU analysis for the revised primary grid took 91.95 s. The two process intervals including CPU imports through the audit exit hook total 459.64 s. Separate CPU checks and report generation are outside the GPU clock.

Each session randomly interleaved the three tasks and 50 trials per pattern (B2, B3, B4 and B3 with repair). Separation used cache release and 1.2 s sleep. The causal timing probe can enter B1 before arrival, switches to the received index once visible and stops to leave decode time. A wall-clock miss means measured duration exceeded D, even if a partial preview was possible. Meeting D alone says nothing about completion. Times below are milliseconds.

| Task | D | p50 | p90 | p95 | p99 | Live misses | Session median range | Lag 1 raw / normalized |
|---|---|---|---|---|---|---|---|---|
| sd | 351.481 | 340.727 | 345.267 | 345.611 | 346.117 | 0.0% | 340.596 / 341.099 | 0.757 / 0.629 |
| shuffle | 1.635 | 1.586 | 1.647 | 1.664 | 1.709 | 16.5% | 1.579 / 1.594 | 0.667 / 0.364 |
| arith | 2.126 | 2.047 | 2.122 | 2.132 | 2.148 | 7.3% | 2.043 / 2.054 | 0.078 / 0.021 |


| Task | B1–4 median ms | B1–4 ratios | 2→1 / 3→1 / 4→1 episodes | Repairs | Late packet at stop |
|---|---|---|---|---|---|
| sd | 20.199 / 34.314 / 48.553 / 62.192 | 1.000 / 1.699 / 2.404 / 3.079 | 250 / 500 / 250 | 250 | 0 |
| shuffle | 0.131 / 0.135 / 0.153 / 0.154 | 1.000 / 1.028 / 1.163 / 1.173 | 250 / 498 / 250 | 244 | 0 |
| arith | 0.177 / 0.190 / 0.200 / 0.212 | 1.000 / 1.073 / 1.130 / 1.195 | 249 / 500 / 250 | 250 | 0 |


| Task | Forecast µs | Setup µs | Probe dispatch µs | Extra planner µs | Repair µs | Decode or verify µs |
|---|---|---|---|---|---|---|
| sd | 3.241 | 110.886 | 6.859 | 11.046 | 82.198 | 52648.639 |
| shuffle | 4.486 | 64.561 | 4.987 | 9.729 | 32.658 | 84.692 |
| arith | 4.465 | 64.902 | 5.118 | 10.127 | 31.132 | 38.456 |

The extra dispatch charge is the median benchmark of a compiled planning call plus a terminal choice on held-in inputs, added conservatively per replay decision. Other component columns show live medians. Steps include CPU dispatch, conditioning copies, CUDA launch and synchronization. Lag 1 uses consecutive pairs within episodes, also divided by the batch median to separate batch changes from residual drift. Per-session quantiles and misses are in timing_summary.json.

SD used the archived 351.4812365 ms deadline and four arrival times, CLIP bank, fp16 512px UNet with classifier-free guidance 7.5, deterministic DDIM updates, CUDA graphs and VAE decoding. BBH used the preregistered warmup median setup plus 12 single-branch services plus verification. Packet times equal setup plus 6, 7, 9 or 10 such services. Candidate packets select one of four prompts or dev instances with offsets 0, 37, 74 and 111 modulo 150. Parsing and bank construction are offline. The receiver has candidate programs and no answer cache.

## Verification and scheduling

Every SHUFF7 instruction performs batched permutation routing followed by a signed linear code, ReLU and linear decoding. Each stage consumes its predecessor. Exact verification compares all seven assignments against an independent CPU swap list and checks the literal answer option. Each arithmetic AST has seven binary nodes. Stage one lifts the eight signed literals into registers. Seven ordered address-selection and gated arithmetic stages compute the root in float64. Only a completed, exactly matching integer earns credit. These small fixed-weight executors measure symbolic state transitions, with no claim of learned language reasoning.

| BBH metric | Accuracy by prefix, starting at zero (%) |
|---|---|
| shuff_full | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 100.000 |
| shuff_query | 10.000 / 9.333 / 15.333 / 26.000 / 39.333 / 48.667 / 65.333 / 100.000 |
| arith_full | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 100.000 |

Each policy receives actual replay elapsed time, past service durations and batch sizes, retained branch depths, the public packet law and observed nonarrival. All B=1…4 shapes fit the measured memory envelope. Admission is static after the memory check. No varying memory pressure is modeled. At a decision, every legal nonempty branch subset and waiting to the next opportunity compete. The receding planner scores repeated-subset continuations with a possible wait, conditions probability on survival, and updates speed from completed services. It replans after each step. After arrival the optimizer can stop, choose any saved true preview, continue, switch conditioning or re-noise from compatible cached prefixes. Symbolic rollback to input is dominated by continuing the correct exact prefix and is pruned in optimization. Live probes measured real resets. No branch can supply a different program's answer.

The blind baseline selects its expected-utility maximizing rule among standard, rolling (faster speed adaptation), mixed tree with repair (different crossing rule) and conservative preview stopping. Selection integrates 4 times × 4 actions × 5 training paths. The aware baseline has the same portfolio, with purchase chosen before observing the signal. It compares the no-buy expectation with the two posterior-optimized rules weighted by forecast probability, including acquisition cost. Ties within 1e-12 favor no purchase. This is Bayes optimization within a finite rollout class. Global Bellman optimality is unproven. The adversarial tests permute future times holding the observed prefix fixed. Arrival action is integrated only after the common speculation spine. The deliberately ineligible oracle has a timed true-action-first replay in clairvoyant_episodes.csv. The oracle column in utilities.csv relaxes time and uses the best realized endpoint as an upper bound.

Each held-out timing session uses the other four to estimate median costs by B and five empirical paths at speed ranks 10/30/50/70/90%. Counterfactual service equals the requested batch median times the held-out step's measured ratio to its own batch median. The original order, setup, decode, verification and acquisition costs are retained. Beyond the observed sequence the episode's median ratio is used. Unobserved repairs use the training median. This transfer assumption preserves bursts but cannot identify all unmeasured transitions. The four timing shapes were profiled directly. The named policies use counterfactual replay. The live probe ran separately.

An initial two-step cap made the mixed rule wait through the arithmetic horizon. The diagnostic is preserved in initial_diagnostic/. I removed the cap, gave both schedulers the same training-only rule search and reran the grid without changing timing data, thresholds or deadlines. This development revision prevents a clean prelaunch freeze claim.

## Finite utility and simultaneous inference

DINOv2 dev scores are split by seed modulo four. The held-out score is transformed before averaging. SLA uses sigmoid(40 × (score − τ)), with step-7 training p90 thresholds 0.999 / 0.999 / 0.999 / 0.999. An empty image and a miss score zero. The archived wrong-prompt repair measurements lack a complete source-by-target grid. We use per-seed means across available destinations as exchangeable repair proxies for all wrong sources. This approximation cannot validate arbitrary repair quality. Actual terminal repair choices are counted below.

All gains are aware minus comparator in percentage points. Each nominal comparison uses 1,000 paired traces, common channel draws and exact weighting of the four actions. Balanced regimes and synthetic q=.85 are nominal. The paired bootstrap samples five sessions with replacement, then 200 traces within each sampled session, 10,000 times. A maximum absolute standardized deviation across 26 contrasts gives critical value 3.144. These simultaneous 95% bands condition on the fixed dev curves and fitted policy. Five short sessions give limited independent evidence. An additional bootstrap in crossed_sensitivity.csv also reweights the repeated base seed or program index. No inference treats prompts or policies as independent samples.

| Metric | Prior | Comparator | Gain pp | 95% simultaneous band | Power | Sessions for 80% |
|---|---|---|---|---|---|---|
| full | skewed | Forecast-Blind-Stochastic | 0.000 | 0.000 / 0.000 | unidentified | — |
| full | skewed | Rolling-Horizon-Stochastic | 8.705 | 6.248 / 11.162 | 1.000 | 5 |
| full | skewed | Mixed-Tree-Plus-Repair | -0.125 | -0.437 / 0.187 | 1.000 | 5 |
| full | skewed | Early-Stop-Best-Preview | 0.100 | -0.321 / 0.521 | 1.000 | 5 |
| full | uniform | Forecast-Blind-Stochastic | 0.000 | 0.000 / 0.000 | unidentified | — |
| full | uniform | Rolling-Horizon-Stochastic | 5.850 | 1.374 / 10.326 | 0.858 | 5 |
| full | uniform | Mixed-Tree-Plus-Repair | -0.375 | -0.906 / 0.156 | 1.000 | 5 |
| full | uniform | Early-Stop-Best-Preview | 0.100 | -0.321 / 0.521 | 1.000 | 5 |
| g1 | skewed | Forecast-Blind-Stochastic | 0.296 | -0.133 / 0.725 | 0.699 | 6 |
| g1 | uniform | Forecast-Blind-Stochastic | 0.351 | -0.080 / 0.782 | 0.692 | 6 |
| root | skewed | Forecast-Blind-Stochastic | 0.000 | 0.000 / 0.000 | unidentified | — |
| root | skewed | Rolling-Horizon-Stochastic | 6.705 | 3.564 / 9.846 | 0.998 | 5 |
| root | skewed | Mixed-Tree-Plus-Repair | -0.305 | -0.853 / 0.243 | 1.000 | 5 |
| root | skewed | Early-Stop-Best-Preview | 0.200 | -0.254 / 0.654 | 1.000 | 5 |
| root | uniform | Forecast-Blind-Stochastic | 0.050 | -0.629 / 0.729 | 1.000 | 5 |
| root | uniform | Rolling-Horizon-Stochastic | 8.850 | 4.293 / 13.407 | 0.840 | 5 |
| root | uniform | Mixed-Tree-Plus-Repair | -0.250 | -1.053 / 0.553 | 1.000 | 5 |
| root | uniform | Early-Stop-Best-Preview | 0.050 | -0.629 / 0.729 | 1.000 | 5 |
| sla | skewed | Forecast-Blind-Stochastic | 2.473 | 1.785 / 3.161 | 1.000 | 5 |
| sla | skewed | Rolling-Horizon-Stochastic | 3.303 | 2.732 / 3.875 | 1.000 | 5 |
| sla | skewed | Mixed-Tree-Plus-Repair | 2.473 | 1.785 / 3.161 | 1.000 | 5 |
| sla | skewed | Early-Stop-Best-Preview | 3.352 | 2.772 / 3.931 | 1.000 | 5 |
| sla | uniform | Forecast-Blind-Stochastic | 3.363 | 2.001 / 4.724 | 1.000 | 5 |
| sla | uniform | Rolling-Horizon-Stochastic | 3.636 | 2.690 / 4.582 | 1.000 | 5 |
| sla | uniform | Mixed-Tree-Plus-Repair | 3.625 | 2.159 / 5.091 | 1.000 | 5 |
| sla | uniform | Early-Stop-Best-Preview | 3.539 | 2.668 / 4.410 | 1.000 | 5 |

Prospective marginal power uses the fixed dev bootstrap SE and a normal approximation, retaining the simultaneous critical value and requiring both the point threshold and positive lower limit. Alternatives are zero for the 0.5 pp equivalence bound, +8 pp against blind and +6 pp against other policies. Session projections assume inverse square-root scaling and 200 traces per session. Some large alternatives exceed the remaining BBH headroom at current baseline accuracy. A zero-variance fallback tie cannot identify power. Joint 80% power is unestablished.

| Metric | Prior | Blind % | Aware % | Rolling % | Mixed % | Preview % | Clairvoyant % | Bought % |
|---|---|---|---|---|---|---|---|---|
| g1 | uniform | 97.095 | 97.446 | 97.167 | 96.992 | 97.095 | 100.000 | 100.000 |
| g1 | skewed | 97.299 | 97.595 | 97.390 | 97.228 | 97.299 | 100.000 | 100.000 |
| sla | uniform | 35.969 | 39.332 | 35.696 | 35.707 | 35.793 | 51.106 | 100.000 |
| sla | skewed | 40.274 | 42.747 | 39.444 | 40.274 | 39.395 | 51.106 | 100.000 |
| exact | uniform | 50.000 | 69.300 | 50.000 | 50.000 | 50.000 | 100.000 | 100.000 |
| exact | skewed | 65.000 | 77.940 | 65.000 | 65.000 | 65.000 | 100.000 | 100.000 |
| full | uniform | 97.325 | 97.325 | 91.475 | 97.700 | 97.225 | 98.800 | 0.000 |
| full | skewed | 97.460 | 97.460 | 88.755 | 97.585 | 97.360 | 98.800 | 0.000 |
| query | uniform | 98.575 | 98.575 | 98.625 | 98.650 | 98.575 | 99.425 | 0.000 |
| query | skewed | 98.690 | 98.690 | 98.340 | 98.705 | 98.690 | 99.435 | 0.000 |
| root | uniform | 94.700 | 94.750 | 85.900 | 95.000 | 94.700 | 99.200 | 40.000 |
| root | skewed | 94.685 | 94.685 | 87.980 | 94.990 | 94.485 | 99.200 | 0.000 |

The last two columns give the ineligible clairvoyant score and the fraction of episodes buying a forecast. The uniform prior assigns 25% to each action. The skewed prior assigns 40%, 25%, 20% and 15%.

| Utility | Uniform pp | Skewed pp |
|---|---|---|
| sla | 3.363 | 2.473 |
| g0.5 | 0.206 | 0.162 |
| g1 | 0.351 | 0.296 |
| g2 | 0.587 | 0.570 |
| g4 | 0.964 | 0.461 |
| g8 | 3.226 | 1.351 |
| g16 | 2.580 | 4.803 |
| g32 | 6.252 | 4.767 |
| g64 | 4.803 | 5.499 |
| exact | 19.300 | 12.940 |
| full | 0.000 | 0.000 |
| query | 0.000 | 0.000 |
| root | 0.050 | 0.000 |

The power curve apart from the γ=1 gate and exact completion are exploratory contrasts. Only SLA tests the finite high-curvature claim. No single critical exponent is inferred.
## Deadline and forecast attacks

| Metric | Prior | -5% | -3% | -2% | -1% | 0% | 1% | 2% | 3% | 5% |
|---|---|---|---|---|---|---|---|---|---|---|
| sla | uniform | 6.320 | 5.909 | 5.157 | 4.970 | 3.363 | 2.241 | 2.749 | 2.572 | 0.666 |
| sla | skewed | 3.030 | 2.152 | 2.631 | 2.163 | 2.473 | 2.237 | 2.262 | 2.403 | 2.446 |
| exact | uniform | 8.675 | 9.000 | 19.300 | 19.300 | 19.300 | 19.300 | 13.950 | 9.175 | 9.750 |
| exact | skewed | 6.540 | 6.190 | 12.940 | 12.940 | 12.940 | 12.940 | 9.540 | 9.785 | 9.910 |
| full | uniform | 1.375 | -0.750 | -0.200 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| full | skewed | 0.395 | 0.000 | -0.140 | -0.030 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| root | uniform | -0.675 | -0.200 | -0.025 | -0.050 | 0.050 | 0.000 | 0.000 | 0.000 | 0.000 |
| root | skewed | 0.005 | 0.410 | 0.225 | 0.150 | 0.000 | 0.120 | 0.055 | 0.255 | 0.000 |

A separate 4 ms setup perturbation keeps arrivals and D fixed and reoptimizes the portfolio. Uniform / skewed gains become 2.564 / 2.307 pp for SLA and 19.300 / 12.940 pp for exact completion. The original deterministic effect size does not transfer directly to these service rates.

A frozen logistic rule reads a serialized backlog and rate before speculation. Load-to-rate ratios 7 and 9 imply 0.85 and 0.15 early probabilities. The queue prefix is synthetic and drives the regime generator. Timing includes local descriptor read and inference, with no radio transport measurement. The forecast stress grid independently uses synthetic symmetric errors and Bayes prior adjustment. Confusion counts are true early/predicted early, early/late, late/early and late/late. ECE uses the two posterior bins. Information is in bits.

| Live probe | EE | EL | LE | LL | Accuracy | ECE | MI |
|---|---|---|---|---|---|---|---|
| sd | 421 | 58 | 75 | 446 | 0.867 | 0.018 | 0.435 |
| shuffle | 433 | 81 | 77 | 409 | 0.842 | 0.008 | 0.370 |
| arith | 424 | 91 | 66 | 419 | 0.843 | 0.022 | 0.375 |


| Synthetic q | Early prior | EE | EL | LE | LL | Accuracy | ECE | MI bits |
|---|---|---|---|---|---|---|---|---|
| 0.65 | 0.2 | 137 | 77 | 268 | 518 | 0.655 | 0.015 | 0.044 |
| 0.65 | 0.3 | 200 | 100 | 245 | 455 | 0.655 | 0.007 | 0.062 |
| 0.65 | 0.5 | 325 | 171 | 174 | 330 | 0.655 | 0.005 | 0.070 |
| 0.65 | 0.7 | 463 | 241 | 104 | 192 | 0.655 | 0.002 | 0.058 |
| 0.65 | 0.8 | 514 | 271 | 74 | 141 | 0.655 | 0.015 | 0.048 |
| 0.75 | 0.2 | 159 | 55 | 192 | 594 | 0.753 | 0.014 | 0.129 |
| 0.75 | 0.3 | 226 | 74 | 173 | 527 | 0.753 | 0.003 | 0.164 |
| 0.75 | 0.5 | 373 | 123 | 124 | 380 | 0.753 | 0.003 | 0.193 |
| 0.75 | 0.7 | 523 | 181 | 66 | 230 | 0.753 | 0.009 | 0.171 |
| 0.75 | 0.8 | 588 | 197 | 50 | 165 | 0.753 | 0.011 | 0.138 |
| 0.85 | 0.2 | 183 | 31 | 117 | 669 | 0.852 | 0.009 | 0.276 |
| 0.85 | 0.3 | 256 | 44 | 104 | 596 | 0.852 | 0.002 | 0.338 |
| 0.85 | 0.5 | 424 | 72 | 76 | 428 | 0.852 | 0.004 | 0.395 |
| 0.85 | 0.7 | 599 | 105 | 43 | 253 | 0.852 | 0.003 | 0.336 |
| 0.85 | 0.8 | 669 | 116 | 32 | 183 | 0.852 | 0.010 | 0.275 |

The same channel draws are paired across tasks and priors. The following decision values are gains in pp over blind after purchase costs.

| Metric | Prior | q=.75, 30% early | q=.75, 70% | q=.65, 20% | q=.65, 80% |
|---|---|---|---|---|---|
| sla | uniform | 1.590 | 0.000 | 0.000 | 0.000 |
| sla | skewed | 0.073 | 0.509 | -0.020 | 0.000 |
| exact | uniform | 6.975 | 0.000 | 0.000 | 0.000 |
| exact | skewed | 0.000 | 0.000 | 0.000 | 0.000 |
| full | uniform | 0.000 | 0.000 | 0.000 | 0.000 |
| full | skewed | 0.000 | 0.000 | 0.000 | 0.000 |
| root | uniform | 0.000 | -0.275 | 0.000 | -0.050 |
| root | skewed | 0.000 | 0.120 | -0.030 | 0.000 |

All 120 regime/prior grid rows, including q=.85 and purchase fractions, are in forecast_degradation.csv. Zeros include cases where the forecast is declined. The full deadline grid has 72 rows.

## Rehearsal, audit and limitations

The independent terminal reconstruction checked 482,000 policy records, with maximum primary score error 0 and 0 selected SD repair endpoints across the grid. A second GPU phase regenerated all 1,536 true previews for seeds 0–47. It decoded the predicted clean sample at each stage and scored normalized DINOv2-with-registers CLS cosine against each branch's own final output. This is a timing rehearsal. Its fidelity curve differs materially from the archive. The permitted inputs do not establish identical preview extraction and preprocessing.

* Archived means by step are 0.099 / 0.366 / 0.666 / 0.820 / 0.906 / 0.967 / 0.995 / 1.000.
* Fresh means by step are 0.270 / 0.298 / 0.399 / 0.488 / 0.570 / 0.748 / 0.943 / 1.000.
* Holding policy choices and calibration fixed, fresh SLA gains are 6.057 / 2.742 pp. These are a sensitivity check only. The primary estimates use the requested archived cache.

The first portfolio replay grouped 8,431 arithmetic batches across incompatible register stages. The diagnostic is preserved in pre_depth_check/. Restricting every rule to the equal-depth groups actually executed on GPU left 0 unequal-depth batches out of 629586 speculative decisions. The profiled arithmetic executor groups equal-depth registers. Prompt slicing, state copying and verification are charged. No DINO score, future packet, BBH reference or true error is a scheduling feature.

**Files and reconstruction.** Run stages through `bash run.sh --mode dev STAGE` from this directory. The live and fresh stages are single-run guarded. The analysis stage fits the policies and uses the measured per-session CPU charges from pre_depth_check/calibration.json to fix replay costs. The verify stage recomputes primary statistics directly from the two eval CSVs. Supplemental reconstructs terminal scores and runs the 4 ms attack. Audit checks causality, integrity and the seed manifest. Report assembles this document and the lock. The final replay repeated analysis, verify, supplemental and audit after the two GPU stages. The report stage then froze the results. Run only on copies for reproduction.

* live_timing_episodes.csv stores synchronized nanosecond traces. Each steps tuple holds branch IDs, dispatch ns, preparation ns including any repair, compute ns, end ns and observed packet or null. Subtract the separately recorded repair cost once when calibrating.
* Eval files use blind, aware, rolling, mixed and stop order. A pipe splits policies, dots split actions within endpoints and completion times. The decimal miss mask uses one bit per action. Each hex plan digit encodes the pre-arrival branch subset with zero for wait. Only nominal rows include all baselines. Endpoint labels, purchase rules and service fits are in calibration.json.
* audit_access.json records Python audit-hook open events, dev RNG seeds and blocked attempts. The stat wrappers guard dataset paths. The application audit does not cover native file access, shell inspection or interpreter startup. The guard denies confirmation without external pinned authorization. No release digest or active confirm evaluator exists in this dev build.
* dev_lock.json records the final dev sources, input, model and result hashes. It is a retrospective development lock. The live GPU measurements and CPU revision did not occur in a single immutable preregistered invocation.

**Decision.** Keep confirmation sealed. Positive finite-utility gains below the required magnitude and a large exploratory completion gain do not establish deployment value across both tasks.
