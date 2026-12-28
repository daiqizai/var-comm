# R31-REV — Independent hostile blind review

**Binding decision: 0 advances, 3 deferrals, 4 kills.**

All seven dossiers contain a mathematically interesting observation. None clears the combined threshold for novelty, resistance to elementary baselines, and a discriminating public-data experiment.

Blind-6 has the strongest surviving scientific question. Blind-3 has the most carefully matched channel construction. Blind-2 has the most promising empirical setting, provided the proposed evidence structures actually occur with sufficient frequency.

I independently checked the toy calculations using in-memory Python enumeration and analytical derivations. I consulted public documentation and primary literature for the data and novelty audits. No files were modified, no Git commands were executed, no datasets were downloaded, and no holdout files were opened. Consequently, dataset availability below means documented public availability. Empirical motif prevalence and archive integrity remain unverified.

## 1. Binding scorecard and individual reviews

| Candidate | Mechanism /10 | Baseline immunity /10 | Two-sided science /10 | Tractability /10 | Total /40 | Binding verdict |
|---|---:|---:|---:|---:|---:|---|
| Blind-1 | 6 | 2 | 5 | 9 | **22** | KILL |
| Blind-2 | 6 | 2 | 6 | 7 | **21** | DEFER_NEEDS_REDESIGN |
| Blind-3 | 7 | 2 | 5 | 9 | **23** | DEFER_NEEDS_REDESIGN |
| Blind-4 | 4 | 1 | 5 | 5 | **15** | KILL |
| Blind-5 | 5 | 1 | 3 | 9 | **18** | KILL |
| Blind-6 | 8 | 3 | 7 | 6 | **24** | DEFER_NEEDS_REDESIGN |
| Blind-7 | 3 | 0 | 2 | 9 | **14** | KILL |

I have distinguished a valid counterexample to a universal intuition from evidence of a novel communication mechanism. A candidate can establish the former while failing the latter.

---

## Blind-1 — One Perfect Parallel Denoising Sweep Destroys a Correct Semantic Majority

### 1. Collapse / verification

**The one-sweep calculation is correct. The repeated-sweep claim requires an important qualification.**

Write the initial posterior as \((0,s,s,r)\), with \(s=0.3,\ r=0.4\). The probability of producing an invalid `00` under independent simultaneous conditional sampling is

\[
z=r\left(\frac{s}{s+r}\right)^2=\frac{18}{245}.
\]

Marginal preservation then determines the entire updated distribution,

\[
q=(z,s-z,s-z,r+z)
  =\frac1{490}(36,111,111,232).
\]

After conditioning on a valid completion,

\[
P_q(A'\ne B'\mid A'\lor B'=1)
=\frac{2(s-z)}{1-z}
=\frac{111}{227}=0.488987.
\]

The majority genuinely reverses.

However, four qualifications materially weaken the story.

- **The 40% → 60% error is a population-majority decision.** A single independent posterior completion has expected XOR error 48% before refinement and \(114/227=50.22\%\) afterward. The advertised 20-point jump requires a distributional decision or sufficiently many samples.
- **Filtering destroys marginal preservation.** Each filtered marginal becomes \(343/454=0.75551\), up from 0.7.
- **Rejection has a compute cost.** Obtaining a valid sample through independent restarts requires \(245/227=1.0793\) attempts on average. Equal numbers of attempted draws do not provide equal numbers of accepted completions.
- **The asymptotic result depends on filter placement.** Running the unfiltered chain to equilibrium and filtering once gives \(6/13\), as claimed. Filtering the population after every sweep gives a different answer.

For the latter protocol, let \(x_t\) denote the probability of either individual XOR state after filtering. Then

\[
x_{t+1}=\frac{12-3x_t}{40+18x_t}.
\]

The filtered XOR probabilities are

\[
0.600000\rightarrow0.488987\rightarrow0.507491
\rightarrow0.504349\rightarrow\cdots\rightarrow0.504804.
\]

**The majority recovers on sweep two.** A persistent inversion cannot be claimed across these two protocols.

**Prior-art collapse.** Gonzalez et al. already gave a two-binary-variable example of synchronous Gibbs sampling converging to an incorrect joint distribution while preserving marginals in 2011. Their supplementary Section A.2 is exceptionally close to the underlying mechanism. The Boolean decision and consistency filter add a particular consequence. [Original paper and discrete counterexample](https://proceedings.mlr.press/v15/gonzalez11a/gonzalez11aSupple.pdf)

The mundane explanation is synchronous Gibbs bias followed by conditioning and a threshold crossing.

### 2. Most lethal baseline

**Coupled parallel conditional sampling.**

Keep both reads stale. Draw a shared uniform \(U\). Generate \(A'=0\) when \(U\) falls below its conditional zero probability and \(B'=0\) when \(U\) falls above one minus its conditional zero probability.

At state `11`, both zero probabilities are \(3/7\). Their intervals are disjoint. At the other valid states, one zero probability vanishes.

This construction:

- Preserves both exact full conditionals.
- Retains parallel execution.
- Produces zero contradictions.
- Recovers the original joint posterior exactly from the stated initialization.
- Requires at most the proposed random-number budget.

Thus stale reads alone do not force the anomaly. Independent conditional randomization matters.

Direct XOR posterior lookup and sequential Gibbs remain additional lethal baselines.

### 3. Cheapest killing experiment

Enumerate the four-state transition kernels for independent parallel sampling, coupled parallel sampling, sequential Gibbs, and no refinement. Evaluate one through ten sweeps under both filtering schedules.

Register finite-bank majority errors alongside population-majority errors. Count rejected draws and empty accepted banks.

This experiment requires negligible CPU and has already exposed the principal failure.

### 4. Data audit

[Stanford's official CLEVR release](https://cs.stanford.edu/people/jcjohns/clevr/) lists 70,000 training scenes, 15,000 validation scenes, scene graphs and an 86 MB image-free archive.

- **Independent unit:** Original scene. Multiple predicates and questions from the same scene remain clustered.
- **Prevalence risk:** CLEVR is procedurally generated. Its [generation code](https://github.com/facebookresearch/clevr-dataset-gen/blob/main/image_generation/render_images.py) randomly samples colors and materials. Under independent uniform attributes, the proposed red-or-metal predicate has probability \(9/16\).
- **Expected result:** That simple generator assumption already predicts initial XOR probability \(14/23=0.60870\) and filtered probability \(2702/5447=0.49605\).
- **Artifact risk:** Predicate choice moves the population across the decision threshold. Searching colors, materials, and combinations until a flip appears would constitute substantial selection bias.

The dataset provides a convenient synthetic source distribution. It supplies no evidence that a deployed masked decoder experiences this particular failure.

### 5. Score and verdict

**6 + 2 + 5 + 9 = 22/40 — KILL**

The one-step witness is valid. The established synchronous-sampling failure, the coupled parallel baseline, and the filtering ambiguity jointly defeat advancement.

---

## Blind-2 — The Shapley Importance Estimation Paradox

### 1. Collapse / verification

**The pivotal probabilities and expected Monte Carlo degradation survive independent verification. The factual-accuracy interpretation does not follow from the game.**

I enumerated all 720 permutations. The pivotal counts are

\[
(216,216,72,72,72,72).
\]

Consequently, the stated Shapley vector is exact.

For a single sampled permutation, assuming uniform random resolution of the five zero-score alternatives,

\[
P(\text{complete})
=2(0.3)\frac25+4(0.1)\frac15
=0.32.
\]

Uniform random selection yields \(4/15=0.266667\).

I also computed the exact multinomial distribution of pivotal counts, with uniform top-two tie-breaking.

| Permutations \(M\) | Expected completion |
|---:|---:|
| 1 | 32.0000% |
| 2 | 32.0000% |
| 3 | 31.0400% |
| 4 | 30.6560% |
| 5 | 29.9552% |
| 8 | 26.7697% |
| 9 | 25.7018% |
| 10 | 24.6432% |
| 20 | 14.4184% |
| \(\infty\) | 0% |

The qualification is that degradation is **weakly monotone in expectation**, with an initial plateau. Individual Monte Carlo trajectories can improve.

There is also an analytical explanation for monotonicity. Sort the pivotal counts \(c_1\ge\cdots\ge c_6\), write \(w_i=3^{c_i}\), and let \(m\) count unselected entries tied with \(c_2\). Under random relabeling, the posterior probability of a particular hub pair is proportional to the product of its weights. The contribution of a count configuration to the next expected completion increment is proportional to

\[
m w_2(w_4+w_5+w_6-w_1).
\]

Positive contributions require at least four equal highest counts. For positive top count \(t\), transferring one count between two tied leaders gives a unique corresponding negative configuration with greater total multinomial-weighted magnitude. All remaining contributions are nonpositive. This yields the initial plateau and subsequent decline.

Three other problems remain.

- The 50%, 66% and 63.33% factual accuracies assume perfect answers on complete evidence and independent fair guessing on incomplete evidence. The cooperative game establishes neither assumption.
- The aligned/crossed intervention preserves exposures, but the selection of aligned pairs already uses knowledge of the proof relation.
- An estimator of average marginal contribution is being used to optimize a constrained coalition objective. Those objectives differ even with infinite estimation accuracy.

**Prior-art collapse.** Fryer, Strümke and Nguyen's 2021 paper already develops Shapley-selection counterexamples, including a complementary-feature example in which ranking favors features that omit a member of both optimal size-two subsets. That is substantially closer than the dossier's redundancy-focused references. [Paper, especially the secret-holder experiment](https://arxiv.org/pdf/2102.10936)

The Monte Carlo convergence curve is the most interesting remaining contribution.

### 2. Most lethal baseline

**Select one hub and one leaf uniformly, using only the two Shapley score levels.**

There are eight hub–leaf pairs, four of which succeed.

\[
P(\text{complete})=\frac48=0.50.
\]

This beats the advertised 32% without knowing which hub connects to which leaf. It uses the same two sentence slots.

An even cheaper conceptual control samples the first sentence according to the exact Shapley distribution and the second uniformly. This exactly reproduces the one-permutation result without inaccurate estimation.

With graph access, shortest-proof lookup reaches 100% completion.

The observed benefit comes from randomized diversification under a defective deterministic selector.

### 3. Cheapest killing experiment

On a non-holdout training partition only:

1. Canonicalize evidence sentences by Wikipedia page and sentence index.
2. Deduplicate evidence sets and remove strict supersets.
3. Count exact occurrences of the six-vertex graph before evaluating any selector.
4. Compare exact top-two, single-permutation top-two, exact-score randomized selection, hub–leaf diversification, uniform random selection, and shortest-proof lookup.
5. Separately evaluate a graph-blind lexical entity-join selector against a frozen verifier.

Every graph-aware selector must receive identical graph information. Gold proof availability cannot be silently granted to the proposed selector alone.

The initial graph census requires no neural inference.

### 4. Data audit

[Official FEVER documentation](https://fever.ai/dataset/fever.html) provides labeled training data, development data, and the matching June 2017 Wikipedia dump.

The [original FEVER paper](https://aclanthology.org/N18-1074.pdf) reports that 16.82% of claims require multi-sentence composition. Its evidence-quality audit found 72.36% recall relative to additional expert annotation.

Those statistics establish meaningful concerns.

- **Independent unit:** Connected components of claims sharing canonical evidence pages, with the component-size distribution reported.
- **Prevalence risk:** Multiple evidence sentences do not imply multiple minimal proof pairs, much less two disjoint two-leaf stars.
- **Annotation risk:** Missing alternative proofs can manufacture apparent hubs, disconnections and incomplete pairs.
- **Access cost:** The claim JSONL contains evidence identifiers. A lexical baseline or independent verifier also needs the corresponding sentence text and a synchronized corpus.
- **Bit accounting:** Two 128-bit identifiers cost 256 bits. The receiver must possess the agreed corpus version and identifier mapping. Candidate-specific proof metadata must be charged separately.

FEVER could test a real selection failure if the motif is sufficiently prevalent. That remains an unanswered empirical question.

### 5. Score and verdict

**6 + 2 + 6 + 7 = 21/40 — DEFER_NEEDS_REDESIGN**

Preserve the Monte Carlo convergence result. Redesign around the measurable frequency and consequences of coalition-selection failure under incomplete evidence annotations. The current engineering claim loses to elementary diversification.

---

## Blind-3 — Distrust Unanimous Predictions Under Third-Order Additive Channel Noise

### 1. Collapse / verification

**The matched-channel construction is mathematically sound under an equiprobable regime mixture.**

The two noise distributions differ exclusively in their three-way parity component,

\[
16(P_Y(e)-P_X(e))=(-1)^{|e|}.
\]

Summing over any coordinate annihilates the difference. All one- and two-coordinate distributions therefore coincide. The probability vectors are permutations of one another, so their entropies and full additive-channel capacities match.

I obtain capacity \(0.344361\) bits per three-bit additive-channel use.

For repetition coding, the complementary-word classes give the following exact posterior errors.

| Received class | Probability | X error | Y error |
|---|---:|---:|---:|
| 000/111 | 4/16 | 1/4 | 0 |
| 001/110 | 3/16 | 0 | 1/3 |
| 010/101 | 5/16 | 1/5 | 2/5 |
| 011/100 | 4/16 | 1/2 | 1/4 |

With rejection cost \(0.2\), regime-aware Bayes risks are \(0.1625\) and \(0.15\), averaging \(0.15625\).

I independently enumerated all eight binary codeword differences \(d\).

| Difference \(d\) | Regime-aware risk | Regime-blind risk | True-CSI hard decoder, blind gate |
|---|---:|---:|---:|
| 000 | .20000 | .200 | .2000 |
| 001 | .18750 | .200 | .1875 |
| 010 | .17500 | .200 | .2000 |
| 011 | .18750 | .200 | .2000 |
| 100 | .15625 | .175 | .1750 |
| 101 | .16875 | .175 | .1750 |
| 110 | .16875 | .175 | .1750 |
| 111 | .15625 | .175 | .1750 |

The advertised optimum is correct. Three findings undermine its interpretation.

**First, repetition is unnecessary.** Difference `100` achieves exactly the same optimum as `111`. One information-bearing position and two known positions suffice.

**Second, unanimity by itself does not explain the gain.** In regime X, pooled nonunanimous forced-choice error is also \(1/4\). A regime-aware gate restricted to unanimity versus disagreement achieves average risk \(0.175\). The improvement requires distinguishing specific dissent patterns.

**Third, the decision rule is classical.** Accept whenever the posterior error is below the rejection cost. This is the established optimal rejection principle studied by [Chow in 1970](https://research.ibm.com/publications/on-optimum-recognition-error-and-reject-tradeoff).

The scientific residue is a carefully constructed example of higher-order channel dependence changing the value of receiver side information.

### 2. Most lethal baseline

A fixed lookup indexed by the one regime bit and three received bits has only 16 entries. Store the optimal ternary decision in each entry.

It attains the exact optimum without learned confidence estimation, repeated semantic predictors, or model-based uncertainty estimation.

The `100` code is an especially damaging equal-bit baseline because it eliminates the interpretation involving repeated semantic votes.

The clean control-bit comparison is valid only if the monitor link can physically carry the source decision in the correct direction and at the required time. That equivalence requires explicit justification.

### 3. Cheapest killing experiment

Enumerate exact risk across all channel differences, regime priors and rejection costs. Register:

- Full-word CSI lookup.
- Unanimity-only CSI gate.
- Full-word blind lookup.
- CSI hard decoder with gate restricted to received words.
- Independently shuffled gate CSI.
- Complemented gate CSI.
- A third-order-dependence-free reconstruction fitted to the matched lower-order statistics.

For `111`, independently shuffled gate CSI gives risk \(0.203125\) under the stated balanced mixture and acceptance convention. Completely reversed CSI gives \(0.25\).

The experiment must prevent the hard decoder from communicating hidden CSI through its confidence output or discretionary tie-handling.

### 4. Data audit

[Stanford's official IMDb release](https://ai.stanford.edu/~amaas/data/sentiment/) provides 25,000 balanced labeled training reviews, an additional unlabeled collection and the documented evaluation split. The [original dataset paper](https://aclanthology.org/P11-1015.pdf) discusses movie-level dependence and its split design.

- **Independent unit:** Movie ID, recovered from the source metadata. Reviews from the same movie cannot be treated as independent.
- **Prevalence risk:** Strongly polarized review labels do not guarantee a balanced frozen classifier output or symmetric classifier mistakes.
- **Artifact risk:** Movie names, rating expressions, review duplication and asymmetric classifier errors change the effective decision prior.
- **Mechanism mismatch:** IMDb contains no observed three-path noise regimes, third-order dependence measurements or channel monitor.

Once the classifier's confusion probabilities are known, the proposed injected channel can be integrated out exactly. The review texts add no additional evidence for the channel mechanism.

### 5. Score and verdict

**7 + 2 + 5 + 9 = 23/40 — DEFER_NEEDS_REDESIGN**

The equal-lower-order-statistics witness deserves preservation. Advancement requires a source of genuinely observed higher-order channel dependence and a credible regime-monitor information constraint. IMDb does not supply either.

---

## Blind-4 — Zero-Single-Modality-Reconstruction Codec

### 1. Collapse / verification

**All main toy numbers reproduce. The coding mechanism is classical syndrome coding.**

For each triple, adjacent XOR measurements identify a binary sequence up to global complementation. The individual bits remain unbiased, giving per-modality BER \(1/2\).

XORing the two terminals' syndromes produces the syndrome of the disagreement mask \(D\). Under independent Bernoulli disagreement with \(p<1/2\), the minimum-weight representative wins.

A triple is incorrectly reconstructed exactly when it has at least two disagreements.

\[
P_{\rm err}=3p^2(1-p)+p^3=3p^2-2p^3.
\]

At \(p=0.05\),

\[
P_{\rm err}=0.00725,\qquad
P_{\rm exact}=(1-0.00725)^2=0.98555256.
\]

The raw baseline gives BER \(2p/6=0.016667\) and exact recovery \((1-p)^2=0.9025\).

I enumerated all \(64\times64\) combinations of latent source and disagreement mask using their exact probabilities.

| Codec | Single-stream BER | Disagreement BER | Exact mask recovery |
|---|---:|---:|---:|
| Raw positions | 16.667% | 1.6667% | 90.2500% |
| Matched transitions | 50.000% | 0.7250% | 98.5553% |
| Visual 3↔4 permutation | 50.000% | 2.6915% | 93.2610% |
| Initial state + first transition | 25.521% | 2.6525% | 85.0832% |

The erasure result also reproduces assuming independent whole-packet erasures of probability 0.2 at the two terminals. Both packets arrive with probability 0.64. Otherwise, the optimal disagreement estimate is all zeros.

The deeper collapse is exact:

\[
HA\oplus HV=H(A\oplus V)=HD.
\]

This is the central structured-coding identity behind [Körner–Marton's 1979 modulo-two sum problem](https://doi.org/10.1109/TIT.1979.1056022). Related lossy formulations are also established in [Adikari and Draper](https://arxiv.org/abs/2206.06973).

The term *zero reconstruction* is additionally misleading. Each modality's four-bit syndrome conveys four bits of information about the original six-bit stream, despite chance-level individual-bit estimation.

### 2. Most lethal baseline

**Exhaustive matched linear syndrome coding.**

There are exactly

\[
{6\brack2}_2
=\frac{(64-1)(64-2)}{(4-1)(4-2)}
=651
\]

two-dimensional binary kernels for full-rank four-bit linear encoders on six-bit inputs.

I enumerated all 651. The proposed transition code attains the minimum disagreement BER of \(0.00725\) within this family.

That result validates its finite-block performance while identifying its classical explanation. The optimum is achieved by a kernel with nonzero word weights \((3,3,6)\).

The proposed run-length baseline is weaker under the artificial iid source. It becomes relevant when real temporal persistence is introduced.

### 3. Cheapest killing experiment

The 651-kernel enumeration is already sufficient to establish the coding-class explanation.

For further falsification, compare:

- Matched optimal syndrome coding.
- Random matched syndrome coding.
- Mismatched kernels.
- Within-triple permutations that preserve the kernel.
- Cross-triple permutations that change it.
- Persistence-aware run-length coding.
- An all-zero disagreement predictor.

The visual permutation changes the overlap of the two transmitted linear subspaces. It is therefore confounded with the number of usable common parity measurements.

### 4. Data audit

The reported Hugging Face authorization failure does not establish dataset unavailability.

The [official LFAV project](https://gewu-lab.github.io/LFAV/) describes 5,175 videos. Its [repository documentation](https://github.com/GeWu-Lab/LFAV) explains that training annotations are video-level weak labels, while event-level audio and visual annotations are provided for evaluation partitions. Original videos are not publicly redistributed by the authors.

The proposed substitutes have additional problems.

- [LLP](https://github.com/YapengTian/AVVP-ECCV20) similarly documents weak training labels and dense modality-specific evaluation annotations.
- [AVE](https://sites.google.com/view/audiovisualresearch/%E9%A6%96%E9%A1%B5) defines events through joint audibility and visibility, which compromises its suitability for measuring modality disagreement.

**Independent unit:** Original video, with overlapping windows, categories and duplicated source clips clustered together.

**Prevalence and artifacts:** Real disagreements occur in runs, annotation boundaries are uncertain, and all-zero windows can dominate. The assumed iid unbiased event streams are especially implausible.

The project's currently documented non-holdout training annotations cannot directly establish the required six-position disagreement targets.

### 5. Score and verdict

**4 + 1 + 5 + 5 = 15/40 — KILL**

A correct and instructive finite-block example of classical structured coding. The required empirical labels are also absent from the proposed accessible training partition.

---

## Blind-5 — Joint Erasure Structure Forces Less Important Feature onto the Best Path

### 1. Collapse / verification

**The numerical optima reproduce. The word “forces” overstates what is identified.**

Both regimes have the stated marginal reliabilities, delivered-count distribution and expected delivered capacity of 1.6 bits for unrestricted independent channel inputs.

I enumerated every deterministic map from four source states into eight possible transmitted triples,

\[
8^4=4096,
\]

and optimized the decoder separately for every delivered subset and observed payload using coordinate-wise weighted Bayes decisions.

| Encoder | X loss | Y loss | Balanced mean |
|---|---:|---:|---:|
| \((B,A,A)\) | .20 | .60 | .40 |
| \((A\oplus B,A,A)\) | .20 | .80 | .50 |
| \((A,B,A\oplus B)\) | .50 | .20 | .35 |
| \((A,A,B)\) | .45 | .25 | .35 |

The exhaustive results confirm:

- Optimal regime-specific loss = 0.20 in each regime.
- Best fixed-encoder mean loss = 0.35.
- Best regime-adaptive MDS mean loss = 0.25.
- The proposed pair of adaptively selected encoders achieves 0.20.

**Decisive nonuniqueness.** The parity-first encoder \((A\oplus B,A,A)\) is also optimal in X.

Up to individual output complementation, the optimal X structures are

\[
(B,A,A),\qquad(A\oplus B,A,A).
\]

The construction forces the best path to carry no standalone information about \(A\) under the fair independent prior. It does not force literal transmission of \(B\).

The shuffled-CSI number also depends on how optimal encoders are selected. Independent regime randomization gives \(0.375\) for the nominated pair and \(0.425\) when the equally optimal parity-first X encoder is substituted, assuming the decoder knows the selected code.

The mundane explanation is simple. In X, paths 2 and 3 are mutually exclusive and collectively exhaustive. Repeating \(A\) across them guarantees its delivery. The receiver can use path 1 for the remaining information.

This belongs to classical multiple-description coding and unequal protection under subset-dependent distortion. [Goyal's overview](https://www.vivekgoyal.org/documents/Goyal_SigProcMag2001_MD.pdf) and [earlier work on correlated path diversity](https://www.sciencedirect.com/science/article/abs/pii/S0923596504000876) establish the broader design context.

### 2. Most lethal baseline

A two-entry regime table implements

\[
X\mapsto(B,A,A),\quad
Y\mapsto(A,B,A\oplus B).
\]

It requires one XOR operation at most and the same feedback information. The 4,096 encoders are an offline search space. They need not be stored at runtime.

A marginally simpler classical controller checks whether a pair of paths covers every delivery outcome and duplicates the higher-weight source bit on that pair.

The clean-bit alternative needs careful accounting. The stated control link runs from receiver to transmitter. Replacing it with a forward source-bearing link changes the physical communication model. Under a genuinely fungible forward-bit budget, sending \(A\) cleanly and repeating \(B\) across the three paths does achieve zero loss.

### 3. Cheapest killing experiment

The exhaustive enumeration already breaks uniqueness.

The next CPU test should perturb the source prior, feature-loss ratio, and joint erasure probabilities while preserving marginals where feasible. Compare against optimal adaptive linear coding, adaptive systematic repetition, optimal fixed nonlinear coding, and control-bit reallocation when physically permitted.

A particularly informative output would be the region of erasure laws where placing a systematic \(A\) on path 1 is strictly suboptimal across every optimal encoder.

### 4. Data audit

[Official COCO 2017 documentation](https://cocodataset.org/dataset/detection-2017.htm) confirms public training and validation object annotations.

- **Independent unit:** Original image, with near-duplicates clustered if found.
- **Prevalence risk:** Person and car indicators are correlated, imbalanced attributes. Images containing neither may dominate eligible observations.
- **Artifact risk:** Detector thresholds, missed objects and correlated detection errors alter the source distribution. Ground-truth annotations and frozen predictions must be distinguished.
- **Mechanism mismatch:** COCO contains no measured joint multipath erasure process, regime persistence, feedback reliability or CSI acquisition costs.

For any fixed four-cell source distribution, the full communication result can be computed directly from that table. Running a detector over additional images supplies no independent evidence for the claimed channel phenomenon.

### 5. Score and verdict

**5 + 1 + 3 + 9 = 18/40 — KILL**

The optimum is real. A classical two-entry controller attains it exactly, the literal forced-placement claim fails, and the proposed dataset supplies none of the channel structure responsible for the reversal.

---

## Blind-6 — Strictly Older, Individually Inferior Observations Beat Fresh Observations

### 1. Collapse / verification

**The strongest mathematical witness in this round. All stated numerical results reproduce.**

For a single sign observation,

\[
c_a=E[YS_a]=\frac{1-a}{\sqrt{\pi(1+a^2)}},
\qquad
R_a=1-c_a^2.
\]

For two observations, Gaussian sign correlation gives

\[
\rho_{ab}=1-\frac{2}{\pi}|\arctan b-\arctan a|.
\]

By central symmetry, the conditional mean lies in the span of the two signs. Thus the exact Bayes MSE is

\[
R_{ab}
=1-\frac{c_a^2+c_b^2-2\rho_{ab}c_ac_b}
{1-\rho_{ab}^2}.
\]

Independent calculation gives:

| Ages | First individual MSE | Second individual MSE | Joint MSE | Sign disagreement |
|---|---:|---:|---:|---:|
| Fresh \((0,0.1)\) | .681690 | .744722 | .677332 | 3.173% |
| Stale \((0.2,2)\) | .804117 | .936338 | .570380 | 28.958% |
| Mixed \((0,2)\) | .681690 | .936338 | **.489517** | 35.242% |

The individual-inferiority reversal is genuine.

Let each delivery probability equal \(0.6\), with conditional co-delivery \(q\). The four delivery probabilities are \(0.6q,\ 0.6(1-q),\ 0.6(1-q),\ 0.6q-0.2\). Feasibility requires \(1/3\le q\le1\).

The exact risk is

\[
R(q)=0.6qR_{ab}
+0.6(1-q)(R_a+R_b)
+(0.6q-0.2).
\]

| Ages | \(q=0.6\) | \(q=0.9\) |
|---|---:|---:|
| Fresh | .746178 | .791344 |
| Stale | .783046 | .752432 |
| Mixed | **.724553** | **.701421** |

The claimed crossover \(q=0.74595350\) is correct.

Two important refinements emerge.

**The old observation at age 2 is negatively correlated with the target.** Individual MSE increases up to age 1 and subsequently decreases. The original example exploits a change in the observation's directional information.

However, the reversal survives even if both older observations retain positive target correlation. Ages \((0.11,0.95)\) yield individual MSEs \(0.750881\) and \(0.999582\), with joint MSE \(0.638137\). Their delivery-risk crossover occurs near \(q=0.89210\).

That strengthens the narrow result.

**Prior-art qualification.** Nonmonotone inference error with information age was already studied by [Shisher and Sun](https://arxiv.org/abs/2208.06948) and in [On the Monotonicity of Information Aging](https://arxiv.org/abs/2403.03380). The cited [correlated Wiener-process result](https://arxiv.org/abs/2510.22288) concerns a different stochastic process and observation model.

The remaining potentially distinctive result is simultaneous individual inferiority, joint superiority, and a co-delivery-dependent reversal under fixed one-bit observation constraints.

### 2. Most lethal baseline

**Transmit the freshest observation and the oldest observation, \((0,2)\).**

This uses:

- The identical fixed sign quantizer.
- Two source bits.
- Two scheduled observations.
- The identical delivery process.
- A four-entry conditional-mean lookup.

It beats both nominated schedules at both registered values of \(q\). It also strictly dominates the stale pair for every feasible \(q\).

No unquantized differential encoder is needed to defeat the scheduling recommendation.

If the encoder does possess both fresh unquantized readings before transmission, the differential baseline can recover \(X\) and \(V\) exactly in the noiseless toy. Sending \(\operatorname{sign}(X)\) and \(\operatorname{sign}(V)\) yields

\[
1-\frac2\pi=0.363380.
\]

That comparison requires additional encoder observation access, which must be explicitly distinguished from the distributed sign-only setting.

### 3. Cheapest killing experiment

Enumerate all unordered two-age schedules drawn from the four proposed ages. Then evaluate a fixed dense age grid with the same quantization rule.

Register:

- Fresh and stale schedules.
- Every mixed schedule.
- Equal temporal-spacing controls.
- Positive-correlation-only schedules.
- Optimized fixed-age sign schedules.
- Differential coding only in the centralized raw-access regime.
- Independent versus correlated delivery.
- Acceleration, velocity-process noise and observation-noise perturbations.

The critical question is whether simultaneous marginal inferiority predicts a meaningful scheduling boundary after controlling for temporal separation, quantization and observation correlation.

The existing mixed-pair calculation already eliminates the recommendation that one should transmit the two stale observations.

### 4. Data audit

The reported ETH 502 error is insufficient grounds for rejecting data availability.

The [current official ASL page](https://projects.asl.ethz.ch/datasets/euroc-mav/) directs users to the [ETH Research Collection](https://www.research-collection.ethz.ch/entities/researchdata/bcaf173e-5dac-484b-bc37-faf97a594f1f), which lists open-access Machine Hall and Vicon archives of approximately 12,096, 5,762 and 5,735 MB.

Significant issues remain.

- **Independent unit:** Flight sequence, with shared environment and acquisition-session dependence acknowledged. Thousands of overlapping windows do not create thousands of independent flights.
- **Transfer:** The official packages are multi-gigabyte archives. A lightweight official trajectory-only route has not been established here.
- **Measurement artifacts:** ETH explicitly documents synchronization limitations between sensor streams and motion ground truth.
- **Undefined transformation:** Real positions require an origin, axis, scale, prediction horizon and sampling interval. Centering a window using future trajectory information would leak the target.
- **Prevalence:** Near-stationary flights, extended hovering and highly correlated neighboring observations can dominate the sampled windows.
- **External validity:** EuRoC can test temporal complementarity in actual motion trajectories. It cannot establish the proposed packet co-delivery law without an additional observed communication process.

Unlike the COCO and IMDb proposals, real trajectories could genuinely falsify the source-side mechanism. The small number of independent flights and the unspecified motion-to-toy mapping make the present pilot premature.

### 5. Score and verdict

**8 + 3 + 7 + 6 = 24/40 — DEFER_NEEDS_REDESIGN**

Retain this candidate as the first redesign priority. Its scientific question survives a meaningful strengthening of the toy assumptions. Its scheduling claim fails the equal-bit mixed-age baseline.

A defensible redesign would investigate when temporal diversity compensates for inferior individual observations under fixed quantization and partial co-delivery, while competing against the entire feasible age-pair family.

---

## Blind-7 — Lossless Coordinate Transformation Reverses Best-of-\(K\) Likelihood Ranking

### 1. Collapse / verification

**The unconditional numbers are correct. The dossier conflates conditional and unconditional error.**

Assume equiprobable categories, independent posterior candidate draws, and an independent latent truth conditional on the received bit.

At \(Y=0\), the two joint densities are indeed 0.08 and 0.20. Linear-area ranking selects class 1 whenever it occurs in the candidate bank.

The conditional error is therefore

\[
R_{\rm linear}(K\mid Y=0)
=0.8-0.6(0.8)^K.
\]

At \(K=8\), this is **69.9337%**, rather than 44.97%. Its limit is 80%.

At \(Y=1\),

\[
R_{\rm linear}(K\mid Y=1)
=0.2+0.6(0.2)^K.
\]

Averaging the two branches produces the advertised numbers.

For \(V=\log U\), the transformed density is \(u\,p(F,u\mid Y)\). The two transformed density intervals are disjoint and favor the posterior-majority category in either branch. Thus

\[
R_{\log}(K)=0.2+0.6(0.2)^K.
\]

| \(K\) | Linear, \(Y=0\) | Linear, \(Y=1\) | Linear overall | Log overall |
|---:|---:|---:|---:|---:|
| 1 | 32% | 32% | 32% | 32% |
| 8 | 69.9337% | 20.0002% | 44.9669% | 20.0002% |
| \(\infty\) | 80% | 20% | 50% | 20% |

The example is an immediate consequence of comparing coordinate-dependent continuous densities.

[Le Lan and Dinh](https://arxiv.org/pdf/2012.03808) explicitly establish that invertible reparameterization can impose arbitrary density-based rankings. Their result substantially subsumes the proposed mechanism.

### 2. Most lethal baseline

Marginalize the nuisance coordinate,

\[
\hat F=\arg\max_f\int p(f,u\mid Y)\,du.
\]

This achieves exactly 20% error, is invariant to the change of coordinate, and requires no candidate generation.

For a baseline forced to select from the identical frozen candidate bank, rank each candidate by its category posterior. This exactly matches the log-coordinate performance for every \(K\) in the toy.

A fixed physical-bin probability score provides another invariant control when finite coordinate precision is imposed.

### 3. Cheapest killing experiment

Enumerate the two received-bit branches and the nine possible category counts in an eight-candidate bank.

Compare:

- Linear density.
- Log-coordinate density.
- Category-posterior ranking.
- Marginal category MAP.
- Candidate category majority.
- Density integrated over matched physical bins.

Repeat under simple monotonic power transformations. No empirical dataset is needed to establish coordinate instability.

### 4. Data audit

[Official COCO detection annotations](https://cocodataset.org/dataset/detection-2017.htm) provide the box geometry and image-level information needed to construct the proposed nuisance variable.

- **Independent unit:** Image. Multiple boxes from one image are dependent.
- **Prevalence risk:** Bus and traffic-light frequencies, area distributions and co-occurrence depart from the balanced, disjoint-support toy.
- **Artifact risk:** Object selection, image resolution, truncation, occlusion, crowd annotations and box quantization strongly influence area densities.
- **Statistical mismatch:** Empirical bounding-box areas have finite precision. A bijection of discrete atoms preserves their probability masses. Obtaining the claimed effect requires an explicit continuous density model or changing bin measure.
- **Mechanism mismatch:** Fitting a density estimator, injecting a BSC and sampling completions does not establish behavior under an exact real-world generative model.

This experiment would primarily measure choices of density estimation, smoothing and coordinate convention.

### 5. Score and verdict

**3 + 0 + 2 + 9 = 14/40 — KILL**

The conditional reporting requires correction. More fundamentally, the coordinate dependence follows from established prior art, and category-posterior ranking removes it on the identical candidate bank.

---

## 2. Mandatory pilot contracts

**No candidate receives `ADVANCE_TO_PILOT`.**

Accordingly, there are zero A–F contracts to register. No pilot execution, dataset transfer, neural training, GPU allocation or holdout access is authorized by this review.

The three deferrals have the following substantive reopening conditions.

| Candidate | Required change before reconsideration |
|---|---|
| **Blind-6** | Incorporate the mixed-age and optimal feasible age-pair baselines, define a causal real-trajectory observation protocol, and establish adequate independent sequence coverage. |
| **Blind-3** | Identify an observed channel or prediction-error process with measurable higher-order dependence, establish monitor acquisition costs, and distinguish full-pattern gating from unanimity-based gating. |
| **Blind-2** | Establish training-only prevalence of the proof motifs, equalize graph information across selectors, and demonstrate an effect beyond exact-score diversification using independent factual verification. |

## 3. Final gatekeeping judgment

The recurring failure across this round is that carefully constructed toy distributions make a restricted heuristic fail, while a small classical decision rule resolves the problem at equal or lower resource cost.

The exceptions worth further investigation are narrower scientific questions concerning quantized temporal complementarity, higher-order dependence in selective decisions, and Monte Carlo attribution under coalition constraints.

**Final R31-REV disposition**

| Decision | Count | Candidates |
|---|---:|---|
| ADVANCE_TO_PILOT | **0** | None |
| DEFER_NEEDS_REDESIGN | **3** | Blind-2, Blind-3, Blind-6 |
| KILL | **4** | Blind-1, Blind-4, Blind-5, Blind-7 |

**The pilot gate remains closed.**