# R5-P2 · When does predictive switching pay for its bit?

**Dev decision — NO-GO.** Keep the confirmation sets sealed. Both real pairs have a substantial cost of forcing two tasks into one prefix tree. That cost alone does not justify buying a delayed bit. At the primary 2/4-bit rate and 95% predictability, switching earns 0.05922 on ChartQA and 0.10172 on CelebA against an equally sized blind code. The extra forward bit buys the blind encoder 0.04009 and 0.12525 respectively. Subtracting those gains leaves **+0.01913 and −0.02353**. Even without a free ACK, both fail the charged criterion.

The break-even condition is simple. Starting with the refinement gap, subtract the cost of imperfect prediction relative to the two specialized codes, then subtract the blind encoder’s improvement from the extra bit. The remaining gain has to reach .03 and its lower confidence limit has to reach .015. At equal weights, even routing the fitted specialists with perfect horizon knowledge would score only +.02577 and −.01081 against blind +1 on these held-out units. These endpoint comparisons apply to the fitted policies on this dev sample.

A narrower positive result occurs at 2/3 bits. At equal weights both charged effects clear the numerical G2 thresholds. Neither survives the graded tests and free-history comparison. The rate sweep is informative about the boundary. It cannot replace the frozen primary rate.

## Review decision

These are the [adversarial review](../../rounds/R5/reviews/R5_adversarial_review.md) gates, with the [experiment plan](../../rounds/R5/R5_experiment_plan.md) thresholds. The unit of comparison is normalized, held-out utility. Primary results use both weight settings, clean feedback and the two symmetric extremes. “Gain” for the operational tests is adaptive minus blind with one extra bit. Equal-rate differences are also reported.

| Gate | Review PASS criterion | Verdict | Evidence |
|---|---|---|---|
| P2-G1 · Genuine refinement gap | ≥0.05 on two independently defined real task pairs | **PASS** | Held-out gaps at equal weights are 0.06586 and 0.11444. At 1:1.5 they are 0.05727 and 0.10804. All exact-match fits are certified. |
| P2-G2 · Charged switching advantage | ≥0.03 normalized utility with lower 95% bound ≥0.015 | **FAIL** | ChartQA misses both thresholds. CelebA is negative. Neither weighting passes. |
| P2-G3 · Nesting control | ≤0.01 gain on naturally nested tasks | **PASS** | Maximum charged gain is zero up to roundoff across all three controls, rates and weights. CLINC uses a balanced-label symmetry proof with a per-unit limitation below. |
| P2-G4 · Channel prediction | Gain ≤0.01 at ρ=0.5, with increasing gains at predictive extremes | **PASS** | Equal-rate gain is zero under independence and after shuffling with refitting. Primary charged curves rise symmetrically. The conditional policy reverses. Toy threshold reproduced. |
| P2-G5 · Loss robustness | Retain ≥50% of the hard-decision advantage under graded task losses | **FAIL** | ChartQA retains 17.1% under Hamming and 3.8% under rank scoring at equal weights. CelebA has no positive primary hard advantage to retain. The full continuous posterior certificate also fails. |
| P2-G6 · Causal information | Gain survives comparison against all free channel observations | **FAIL** | Free history gives the same policy and zero incremental purchased-bit value. With history and one extra forward bit, the competitor wins both primary comparisons. |

The causal audit required by the plan was executed. The stricter review test requires the effect to survive that audit. The conditional real-image probe was **NOT_RUN** because G2 and G5 failed. No neural codec was trained. No confirmation run was made.

## Primary evidence

For clean ρ = 0.95 the results are identical to ρ = 0.05 in expectation under the paired design. The bracketed intervals use 10,000 paired source-unit draws. The two specialized scores are unweighted conditional task utilities.

| Pair | B weight | Short | Long | Blind | Blind +1 | Adaptive | Refinement gap | Charged gain [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ChartQA | 1 | 1 | 1 | .93414 | .97423 | .99336 | .06586 | .01913 [.01254, .02609] |
| ChartQA | 1.5 | 1 | 1 | .94273 | .97663 | .99339 | .05727 | .01676 [.01129, .02253] |
| CelebA | 1 | .76459 | 1 | .76785 | .89310 | .86957 | .11444 | −.02353 [−.03277, −.01436] |
| CelebA | 1.5 | .76459 | 1 | .79780 | .90959 | .89332 | .10804 | −.01627 [−.02356, −.00900] |

For equal weights the held-out refinement intervals are [.05498, .07732] and [.10608, .12281] respectively. The folds learn optimal codes for empirical training distributions. Generalization can change the measured gap in either direction. In particular the mean **training** gaps for ChartQA are .05097 and .04387, the latter below .05. CelebA gives .11128 and .10322. [Training optima](training_optima.csv) and [held-out estimates](rho_sweep.csv) keep these quantities separate. Certified training optimality does not certify the unknown population optimum.

### When the rate changes

| Pair | Short / long bits | Charged gain, equal weights [95% CI] | Charged gain, 1:1.5 | Equal weights, 3% flips | Equal weights vs free ACK +1 |
|---|---|---:|---:|---:|---:|
| ChartQA | 1 / 2 | −.03763 [−.05040, −.02532] | −.05596 | −.03815 | −.10178 |
| ChartQA | 2 / 3 | .03036 [.02254, .03860] | .02631 | .02664 | −.01939 |
| ChartQA | 2 / 4 | .01913 [.01254, .02609] | .01676 | .01554 | −.00407 |
| CelebA | 1 / 3 | −.04912 [−.05948, −.03895] | −.03823 | −.05439 | −.15085 |
| CelebA | 2 / 3 | .03676 [.02659, .04698] | .03689 | .02555 | −.14776 |
| CelebA | 2 / 4 | −.02353 [−.03277, −.01436] | −.01627 | −.03040 | −.11836 |
| CelebA | 3 / 4 | .08231 [.07437, .09014] | .06651 | .06871 | −.01400 |

With only two short bits CelebA cannot describe all eight expression states. The extra bit makes that possible. With three short bits the adaptive arm already has that capability. The resulting difference between the last two rows illustrates why mutual information alone cannot predict the decision. The intervals are pointwise and do not correct for selecting a rate from the sweep.

### Prediction, noise and history

![At the same rate, switching helps both pairs away from independence. After the extra bit, ChartQA peaks below the target and CelebA stays negative.](predictability.png)

The figure uses the seven measured channel settings with straight lines between points. Whiskers show pointwise paired source-unit bootstrap intervals. [Source data](rho_sweep.csv) and [plot code](plot.py) are included.

| ρ | ChartQA equal rate | ChartQA charged | CelebA equal rate | CelebA charged |
|---:|---:|---:|---:|---:|
| .05 or .95 | .05922 | .01913 | .10172 | −.02353 |
| .15 or .85 | .04593 | .00584 | .07629 | −.04897 |
| .30 or .70 | .02532 | −.01478 | .03819 | −.08707 |
| .50 | .00000 | −.04009 | .00000 | −.12525 |

With the previous packet long, moving from ρ = .05 to .95 changes the chosen code's (A accuracy, B accuracy) from (1, .87056) to (.86369, 1) on ChartQA and from (.76459, .76581) to (.49000, 1) on CelebA. Balanced permutation of previous bits gives zero equal-rate gain when optimized for independence. Freezing the predictive policy instead loses .00057 and .01275 at the extremes. A shuffled signal leaves the extra forward bit valuable.

Without ACKs the equal-rate gain measures the value of buying history. With ACKs the same previous state is already available and the Bayes action is unchanged. Charging an additional forward bit to the buyer makes the comparison worse. The 3% column above uses a noisy signal known at both ends, an optimistic assumption. As a deployment check, the transmitter alone sees the flip in [channel checks](channel_checks.csv). The receiver decodes using its true previous state with deterministic address ordering. Equal-weight primary charged gains become .01454 and −.03705. This is a feasible mismatched decoding check, with no claim of joint optimality for a hidden flip.

### Graded utility at 2/4 bits

| Score | ChartQA charged, equal / 1:1.5 | CelebA charged, equal / 1:1.5 | Certification |
|---|---:|---:|---|
| Exact | .01913 / .01676 | −.02353 / −.01627 | Global |
| Bitwise Hamming | .00326 / .00387 | −.01134 / −.00366 | Global |
| Rank and spread | .00072 / .00200 | — | Global |
| Brier | .01103 / .01316 | −.00481 / .00170 | Unrestricted search incomplete |
| Bounded log score | .00777 / .00681 | .00023 / .00243 | Unrestricted search incomplete |

ChartQA Hamming averages the two position bits for A and three pairwise comparisons plus the spread bit for B. The separate rank score keeps A exact and averages normalized Kendall agreement on the three non-maximal items with spread-bit accuracy. CelebA uses the mean correct bits within each task. At the favorable 2/3 rate, equal-weight Hamming retains only 29.8% and 18.0%, respectively. Retention is undefined when the hard advantage is nonpositive. See [all loss comparisons](graded_loss_comparison.csv).

## Data and inference

Only the four specified dev inputs and the 1,056 manifest-listed validation CSVs were opened as data. Their digests were checked, including each individual table. [Input and design lock](dev_lock.json) records the core sources, full hashes and settings before the real fits. [Access audit](audit_access.json) records Python open events after hook installation, including worker events. The hook checks paths before opening them. The code never enumerates the external dataset tree. The audit covers Python events only.

* **ChartQA** retained 873 and dropped 183. The first column with at least four finite values wins, in file order. Parsing accepts grouped thousands, Unicode minus and a trailing percent sign in displayed units. Only the first four valid rows enter. A is the zero-based position of the maximum. Stable descending order resolves ties by row index. B encodes the relative permutation of the three other rows after removing the maximum, plus a strict above-median bit for range divided by maximum absolute magnitude. A zero denominator gives zero. The median is fitted separately on each training split. The nested task uses the full four-row permutation. See the [table filter](chartqa_filter.csv).
* **Secondary growth task** had 475 tables with at least two qualifying columns. The first and last such columns shared four valid rows on 471. A is the first-column leader among those rows and B ranks signed last-minus-first differences in displayed units, from largest to smallest. The primary-rate equal-weight gap is .10085, with charged gain −.00409 [−.01948, .01141]. Columns often lack calendar labels. Only 42 have both endpoint headers explicitly in 1900–2099. That small sensitivity subset gives .10774 [.03988, .17679] charged gain. It is too small and distinct to substitute for the primary pair.
* **CelebA** has 2,451 profiles and 40 attribute columns, an image struct and a prompt. There is **no celeb_id**. A packs Smiling, Mouth_Slightly_Open, Big_Lips. B packs Black_Hair, Blond_Hair, Wavy_Hair, Bangs. The nested control uses the first two A bits and appends High_Cheekbones and Narrow_Eyes. Positive values mean present. The parquet bytes were hashed and the attribute columns read without decoding images. Row-level inference cannot account for repeat identities.
* **CLINC150** has 3,100 validation rows, including 100 excluded OOS rows. The 15,044-row train file was checked for schema and vocabulary only. **Both files contain only id, text and intent.** No official intent-to-domain key was supplied. Every intent contributes 16 training and four held-out rows per fold. For any balanced 10-domain grouping of 15 intents each, relabeling intents within the balanced design preserves the entire distribution of paired scores. The aggregate control is exact under that assumption. Per-unit domain indices in the CSV are sorted-intent blocks of 15, a representative of this symmetry. They cannot identify a particular utterance's official domain.

| Pooled out-of-fold labels | H(A), bits | H(B), bits | I(A;B), bits | Observed joint states |
|---|---:|---:|---:|---:|
| ChartQA | 1.06147 | 2.30602 | .45292 | 47 / 48 |
| CelebA | 2.67477 | 2.90234 | .05159 | 94 / 128 |
| CLINC balanced | 3.32193 | 7.22882 | 3.32193 | 150 / 150 feasible |

All three nested controls have H(A given B) = 0. At primary rates their equal-weight charged gains are −.03771, zero and −.29333 respectively. The largest same-rate gain over all nested rates is .01700 for CelebA at 2/3 with B weight 1.5. That exceeds .01 if the equal-rate comparison is used instead of the charged quantity. Finite leaf capacity per prefix matters even for a deterministic hierarchy.

Folds are deterministic random permutations modulo five with seed 512052, stratified by intent for CLINC. Only the four fitting folds supply counts, medians and policy selection. Tables and profiles receive one held-out prediction per configuration. The channel is independent of the source. Every source sees the same 4,000 stratified stationary two-step Markov paths per condition, represented by exact transition and flip counts in [paired traces](paired_traces.csv). This integrates the one-step law exactly, with half long delivery. No synthetic independent redraw across arms or treatment of traces as extra source units is involved. Resampling uses 10,000 paired draws of held-out units with replacement, sharing each draw across arms and reporting percentile limits. This conditions on the fitted folds and integrates channel randomness. It does not include uncertainty from refitting or from longer time correlations.

## What was optimized

For the empirical tasks the short horizon scores A and the long horizon scores B. Full-information expected utility is (1 + w)/2. The reported blind utility is (short accuracy + w × long accuracy)/(1 + w), with w equal to 1 or 1.5. The refinement gap replaces the two accuracies by their separate optima and subtracts the blind value. The charged gain subtracts the optimized blind code at one more bit **at both horizons**. The adaptive code at posterior p maximizes (1 − p) × short + p × w × long. A flipped previous observation changes the posterior for observed long to e + (1 − 2e)ρ and observed short to its complement.

### Why the discrete comparator is unrestricted

Let P = 2^b1 and L = 2^(b2−b1). A binary variable x[a,b] indicates a distinct pair of prefix and leaf answers. Integer k[a] counts prefixes answering a. Sum k ≤ P, and row a can select up to Lk[a] distinct b values. Repeated identical pairs give the same score. Every tree compresses to this form, and packing each selected row into blocks of L gives a valid tree in the opposite direction. The encoder can select any active pair for each joint source state. Randomization cannot improve a linear expectation with fixed decoders.

For exact match let y and z mark the prefix and leaf labels present anywhere. With nonnegative weights α and β, a state's best score is

    min(α,β) × (x[a,b] + OR(y[a],z[b]))
    + max(α−β,0) × y[a] + max(β−α,0) × z[b].

This permits the best answer for either horizon even when the joint pair is absent. For graded scores the model sums consecutive utility increments, each available if some selected pair reaches the corresponding threshold. This is an exact finite-level formulation for these discrete losses. A common optimizer at two weight ratios certifies the entire interval between them by linearity. Specialized single-task hard decisions use top-k mass, and graded ones enumerate all output subsets. [Solver records](solver_gaps.csv) distinguish HiGHS results from derived optima. A common codebook on an interval may have tie choices on unseen states. The final pipeline explicitly maximizes the deployment score on each such state, without using any held-out frequencies. Replay found and corrected 84 held-out routing instances across 36 policies, with no change to the gate verdicts. No training likelihood or fitted decoder changed.

For CLINC the base budgets have 4 or 8 prefixes of 8 leaves. Distinct domains each with eight intents attain both task optima. At 16 prefixes, assigning a second prefix to a domain adds at most seven new matched intents. For d active domains at most 8d + 7 min(d,16−d) intents can be jointly correct. Unused positions can cover missing domains' intents or trade a domain answer for an intent. Maximizing this counting bound over d verifies the constructed code for every posterior, including 122 jointly recoverable intents when all ten domains are represented.

### Solver acceptance and the unresolved continuous problem

All 3,426 HiGHS calls returned SciPy status 0 with HiGHS status 7 (Optimal). The largest reported relative gap was 3.8604 × 10⁻¹⁴. The worst exact-match gap is below 10⁻¹⁵. Hamming and Kendall are also below 10⁻⁴. The initial sanity check independently enumerated small trees for exact and graded scores. The final audit replays 6,400 discrete policy fits including analytical ones, checks prefix packing and score maximization, and reconciles per-unit means with the sweep.

**The requirement that every optimization close to 10⁻⁴ was not met.** A posterior forecast can vary continuously with the composition of each cell. The fixed-answer formulation alone cannot certify this problem. For a K-class probability vector q and true label j, Brier utility is 1 − ‖q − eⱼ‖²/2. Unbounded log loss cannot have a finite worst case, so the log experiment imposes qⱼ ≥ ε = 10⁻⁶ and uses log(qⱼ/ε) divided by log((1 − (K−1)ε)/ε). The matching full-information forecast scores one. Log results depend on the chosen floor.

* Specialized posterior scores use exact subset partition DP. The unrestricted progressive search enumerates partitions up to relabeling, fits cellwise empirical Bayes forecasts, and bounds unassigned mass by perfect performance. Complete small 2 × 4 checks close for both proper scores. Real searches used 1,500 branch nodes per primary condition and 300 at other rates. Alternating assignments, one-state moves, reuse of feasible codes and pure-prefix DP improve incumbents. They supply no independent optimality guarantee.
* The upper bound intersects the exact attainable MAP accuracy hull with specialized caps. For each task the Bayes risk dominates c times MAP error, where c is the smallest risk-to-error ratio on uniform distributions over 2 through K labels. A sorted posterior is a convex combination of distributions uniform on its leading labels, so concavity of Bayes risk proves this inequality. Intersecting the linear constraints and examining vertices gives the LP bound. A second bound assigns h prefix modes to each label. Correctly routed states then have at most hL leaf forecasts. Extending those forecasts to misrouted mass costs at most one per unit, which yields a row-wise DP lower bound on loss.
* Only **384 of 2,800** real unrestricted progressive proper-score fits met the target. **1,126 Brier and 1,290 log fits remained open**. Worst relative gaps were **.04954 and .03221**, respectively. These bounds concern the fitted objective, not the paired test difference. Use those rows as diagnostics. The discrete G5 failure already follows from certified partial-credit comparisons.
* A [deeper audit](posterior_challenge.csv) repeated the 120 primary charged fits for both proper scores, both weights, five folds and both sources. It allowed 30,000 nodes per fit, 20 times the original primary budget. The same 20 fits certified, 100 remained open, the worst gap in that subset was .02106, and no incumbent improved. These are repeat checks and are excluded from the 2,800 count.
* Rows ending in `_shared` additionally certify a smaller forecasting family. Each horizon uses one continuous confidence for the chosen class and spreads the remaining mass uniformly. Optimized confidence gives a convex nondecreasing function of hit rate. Supporting-line MILPs enumerate the relevant accuracy hull vertices. This sensitivity analysis does not satisfy unrestricted cellwise certification.

## Analytical reproduction and interpolation

The review toy rewards **both** answers at **either** horizon. The real-data experiment above follows the separate horizon objectives in the task brief. The toy bound cannot be transferred numerically to the real scores.

For independent uniform 12-bit A and 24-bit B, the extra bit permits 2¹³ short and 2²⁵ long transcripts. A short transcript names one B, so its success probability is at most 2¹³/2²⁴. A long transcript determines both its short answer and final answers, so either joint success with long B has probability at most 2²⁵/2³⁶. Both bounds equal 2⁻¹¹. Writing a, a′ and b for short A, long A and long B success, all eight Boolean cases satisfy

    (a+a′)/2 + 3b/4 ≤ 1 + 3(a+a′)b/8.

Adding the short B contribution gives blind +1 ≤ 1 + 1.5 × 2⁻¹¹ = **1.000732421875**. Sending A on the predicted short branch and B on the predicted long branch guarantees 0.5 + 0.75q for q = max(ρ,1−ρ). At either extreme this is **1.21250**. Strict separation of these bounds starts at **q > 2051/3072 = 0.667643229166…**. This is the crossing of the two guarantees. The exact optimum may separate sooner.

For the [41-point synthetic sweep](interpolation.csv), A has four equiprobable values and B has a four-way head and an independent four-way tail. With probability λ the head equals A, otherwise it is redrawn uniformly. Both marginals remain fixed. At 2/4 bits, equal weights and q = .95, globally fitted trees give the following values.

| λ | I(A;B), bits | Refinement gap | Charged gain |
|---:|---:|---:|---:|
| 0 | 0 | .37500 | .21250 |
| .25 | .11976 | .28125 | .15938 |
| .50 | .45121 | .18750 | .10625 |
| .75 | 1.00661 | .09375 | .05313 |
| 1 | 2 | 0 | 0 |

The transition is smooth along this family. The real results show why a transmitter also needs to know the rate pair, loss and free transport information before assigning any value to feedback.

## Reproduction and files

Run `bash run_dev.sh --mode dev` from this directory. The script uses the specified Python 3.10 environment, CPU only, local cache and temporary paths, and isolated single-threaded HiGHS workers. The sanity check runs first. Confirmation is disabled without an external authorization verifier. No confirmation command is part of the pipeline.

* [Sanity](sanity_check.json), [toy](toy.json), [source and fold statistics](source_stats.json), [summary](summary.json), [solver diagnostics](solver_gaps.csv)
* [ChartQA units](chartqa_per_unit.csv), [CelebA units](celeba_per_unit.csv), [CLINC units](clinc_per_unit.csv), [channel checks by unit](channel_checks_per_unit.csv)
* [All 840 rate, loss, weight and channel rows](rho_sweep.csv), [graded comparisons](graded_loss_comparison.csv), [paired path counts](paired_traces.csv)
* [Replay log](replay.log), [replay comparison](replay_check.log), [post-run hashes](receipt.json). The execution receipt covers later scripts and outputs separately from the original design lock.

The figure is a local 1320 × 650 PNG rendered from the CSV using Cairo. The design follows the common-scale and redundant-marker guidance in the scientific-visualization skill from [Kassis et al., Scientific Agent Skills (2026)](https://doi.org/10.48550/arXiv.2609.00065). No external data enter the plot.

### Replay and follow-up checks

An end-to-end replay took 140 seconds. The 12 checked files, including the raw outcomes, full sweeps, summary and design lock, matched byte for byte. The timing columns in solver diagnostics are run-specific. After the base run, the following commands reproduce the deeper audit and figure from the local fitted policies and CSVs. The audit appends separately labeled rows to the solver ledger.

```bash
PY=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
export CUDA_VISIBLE_DEVICES="" TMPDIR="$PWD/.cache" XDG_CACHE_HOME="$PWD/.cache"
"$PY" -B challenge.py --mode dev
"$PY" -B plot.py
```
