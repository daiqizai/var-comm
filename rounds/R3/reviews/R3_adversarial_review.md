# Round 3 — Blind adversarial review

## Executive decision

**Advance two candidates. Defer three. Kill two.**

I independently reconstructed all seven witnesses in Python, using exact rational arithmetic for discrete probabilities and exhaustive enumeration where applicable. I also tested several extensions beyond the submitted witnesses, including larger bit budgets, alternative loss functions, block coding, and finite wrong-answer penalties.

The most important finding is that **mathematical correctness and scientific novelty diverge substantially across this round**. Several examples are correct consequences of familiar decision-theoretic mechanisms whose apparent paradox disappears under a slightly stronger formulation.

| Rank | Candidate | Mathematical witness | Primary vulnerability | Verdict |
|---:|---|---|---|---|
| 1 | **R3-Cand-2** | Confirmed, including open interval | Natural prevalence of negative dependence | **ADVANCE_TO_EXP** |
| 2 | **R3-Cand-1** | Confirmed under additional assumptions | Classical rejection theory, imperfect verification | **ADVANCE_TO_EXP** |
| 3 | R3-Cand-6 | Confirmed with misleading comparison | Artificial OOD construction, four-bit escape | REVISE_AND_DEFER |
| 4 | R3-Cand-4 | Confirmed for particular losses | Unspecified loss, block coding counterexample | REVISE_AND_DEFER |
| 5 | R3-Cand-7 | Confirmed under hard certification | Random-access communication, reward construction | REVISE_AND_DEFER |
| 6 | R3-Cand-3 | Confirmed with coverage qualification | Objective mismatch, disappears at two bits | KILL |
| 7 | R3-Cand-5 | Confirmed | Classical memory bottleneck | KILL |

I would leave the other two experimental advancement slots unused.

The supplied review workspace was empty. Consequently, the mathematical results below are executed verification results, while the real-data experiments are proposed preregistrations. I have neither accessed nor evaluated locked confirmation examples.

---

# 1. R3-Cand-1 — Credible disagreement

**Verdict: ADVANCE_TO_EXP — Rank 2**

### Independent mathematical audit

The witness requires four assumptions that should be stated explicitly.

- \(X\) and \(L\) are conditionally independent given \(Y\), with symmetric binary errors.
- The three channel uses experience independent flips conditional on the block's \(p\).
- Verification returns the correct answer with certainty.
- The three channel states have equal prior probability in the static-policy comparison.

Under these assumptions, a received majority with \(j\) agreeing bits has reliability

\[
s_j=0.04+\frac{0.92}
{1+\left(p/(1-p)\right)^{2j-3}}.
\]

On disagreement, the posterior probability that the local answer is wrong is

\[
q=\frac{s}{4-3s}.
\]

Verification is strictly optimal when both possible predictions have error exceeding \(0.25\). Solving \(0.25<q<0.75\) gives precisely

\[
\boxed{\frac47<s<\frac{12}{13}}.
\]

My enumeration reproduced the following results.

| Crossover | \(s_3\) | \(s_2\) | Unverified error | Verification rate | Optimal risk |
|---:|---:|---:|---:|---:|---:|
| 0.48 | 0.554966 | 0.518400 | 0.200000 | 0% | 0.200000 |
| 0.38 | 0.787823 | 0.610400 | 0.200000 | 40.2548% | 0.168153 |
| 0.02 | 0.959992 | 0.941600 | 0.041089 | 0% | 0.041089 |

I also enumerated all four possible codeword distances, retaining the complete received word for Bayesian decoding.

| Distance | State-aware risk | State-blind risk |
|---:|---:|---:|
| 0 | 0.200000 | 0.200000 |
| 1 | 0.148253 | 0.157702 |
| 2 | 0.140407 | 0.150040 |
| 3 | **0.136414** | **0.149293** |

The claimed improvement is correct.

A common implementation mistake would be to discard the received word's reliability information through hard majority decoding. That would change the experiment.

### Adversarial stress tests

**Five-bit repetition weakens the headline.** I reran the same experiment with five channel uses.

| Crossover | Classification error | Verification rate | Risk |
|---:|---:|---:|---:|
| 0.48 | 0.200000 | 2.829% | 0.199569 |
| 0.38 | 0.191364 | 38.049% | 0.155284 |
| 0.02 | 0.040071 | 0% | 0.040071 |

The verification hump survives. The exact zero classification value at the submitted intermediate operating point disappears.

**Verifier imperfection matters even more.** Under a verifier with constant residual error \(e\), the effective invocation cost becomes \(0.25+e\).

At \(p=0.38\), I obtained:

| Residual verifier error | Verification rate | Optimal risk |
|---:|---:|---:|
| 0% | 40.25% | 0.168153 |
| 2% | 40.25% | 0.176204 |
| 5% | 9.60% | 0.182592 |
| 10% | 9.60% | 0.187390 |

Just five percentage points of residual error destroy most of the verification volume.

### Occam's razor

The underlying explanation is classical rejection geometry. As posterior uncertainty moves through a rejection region, invocation frequency can increase and then decrease.

The scientifically interesting part is the separation between **information that changes decisions and information that changes the value of acquiring further evidence**.

The proposal must distinguish that contribution from established learning-to-defer theory, including [Mozannar and Sontag](https://proceedings.mlr.press/v119/mozannar20b), and from preservation-aware escalation in [Arbiter](https://arxiv.org/abs/2612.34290).

### Most lethal equal-resource baseline

**A jointly optimized Bayesian deferral policy with a state-blind receiver, full received-word likelihoods, calibrated conditional verifier-success estimates, and the same expected verification budget.**

Optimize the entire static policy over the channel-state mixture, allowing it to infer channel quality from received words. Match expected verification expenditure as a separate comparison.

A confidence threshold applied to majority-decoded messages would be an inadequate baseline.

### Cheapest real-data falsification

Use **CLINC150 first**.

- Local model uses character features.
- Remote model independently uses word features.
- Expensive verifier uses a richer frozen or separately trained classifier.
- Define the binary task as in-scope versus OOS.
- Transmit the remote prediction using 3- and 5-bit repetition, with soft decoding.
- Evaluate \(p\in\{0.02,0.10,0.20,0.30,0.38,0.44,0.48\}\).
- Estimate verifier performance conditional on disagreement, local confidence and received reliability using development data.

FSDD is useful for a secondary acoustic replication. Its two held-out speakers cannot establish population-level speaker generalization.

**Preregistered pass gates**

1. Intermediate verification exceeds both endpoints by at least **10 percentage points**.
2. Intermediate unverified accuracy improvement lies within an equivalence margin of **±0.5 pp** at a development-selected operating point.
3. Verification-aware risk improves by at least **0.010 absolute** over local-only inference.
4. State awareness improves risk by at least **0.005 absolute** over the optimized static baseline.
5. The hump and positive risk improvement survive an imperfect verifier and the five-bit experiment.

Require paired confirmation intervals supporting the directional improvements. Equivalence requires an equivalence test, not a nonsignificant difference.

**Kill** if calibration eliminates the advantage, if only the perfect verifier produces it, or if the verification hump disappears at five bits.

**Why advance:** The example is easy to explain, inexpensive to falsify, and admits a deeper research program involving correlated experts, conditional value of information and channel-aware resource allocation.

---

# 2. R3-Cand-2 — Posterior sampling reverses downstream informativeness

**Verdict: ADVANCE_TO_EXP — Rank 1**

### Independent mathematical audit

This is the strongest witness in the dossier.

I reconstructed the six equiprobable states. In binary notation, their support is

\[
000,\;010,\;011,\;100,\;101,\;111.
\]

I enumerated the complete joint distribution of the original state, observation branch and independent posterior reconstruction.

| Metric | Weak channel | Strong channel |
|---|---:|---:|
| \(P(Y'=Y)\) | 0.541667 | 0.555556 |
| Bayes log-loss, bits | 0.954434 | 0.959344 |
| Bayes Brier loss | 0.234375 | 0.236111 |
| **Bayes classification error** | **0.375000** | **0.388889** |

The final row is an additional result from my enumeration. The inversion extends to ordinary Bayes classification error.

The reconstruction marginal is exactly uniform over the original six states under both channels.

For centered signed \(Y\), the conditional expectation operators satisfy

\[
K_wY=\frac p3 S,\qquad
K_sY=\frac13[pS+(1-p)T].
\]

Consequently,

\[
\boxed{
B_s-B_w=\frac{(1-p)(5p-3)}{108}
}
\]

which is strictly positive over \(3/5<p<1\).

I verified the identity using exact fractions at 101 crossover-mixture values.

The stated open interval applies to Brier loss. The log-loss inversion has a different boundary. At \(p=0.6\), for example, the stronger channel already has slightly better log-loss.

### Provenance intervention

Making the observation branch available to the downstream classifier gives:

| Metric | Weak + provenance | Strong + provenance |
|---|---:|---:|
| Log-loss | 0.938722 | **0.918296** |
| Brier | 0.229167 | **0.222222** |
| Classification error | 0.375000 | **0.333333** |

The intervention works exactly.

There is, however, a rate-accounting issue. The renderer already knows which observation branch generated its posterior. Forwarding that information to a downstream component may require zero additional physical-channel bits.

If it must be serialized separately, lossless branch transmission costs one fixed-length bit or asymptotically \(h_2(3/4)=0.811278\) bits per example. The branch is independent of the posterior reconstruction marginal.

That does **not** establish the minimum information needed merely to eliminate the inversion. A partially informative tag may suffice.

### Occam's razor

The mechanism is hidden observation provenance combined with negatively aligned predictive projections.

For a general centered binary target, write

\[
u=E[Y\mid S],\qquad v=E[Y\mid T].
\]

The recoverability difference depends on

\[
2p(1-p)\langle u,v\rangle
+(1-p)^2\|v\|^2.
\]

An inversion requires sufficiently negative alignment. Conventional redundant sensors often have positive alignment, which would prevent this particular reversal.

This is the decisive real-data uncertainty.

The terminology should also be corrected. Blackwell's theorem remains intact. The stronger raw experiment dominates the weaker experiment. Their channel-specific posterior-sampling transformations need not preserve that ordering.

The distinction is especially relevant to [generative rate-distortion-perception](https://proceedings.mlr.press/v97/blau19a.html) and [semantic transferability of generative RDP systems](https://arxiv.org/abs/2610.34697).

### Most lethal equal-resource baseline

**A provenance-aware Bayes downstream decoder receiving the original observation metadata already available to the renderer, with the reconstruction and physical communication budget unchanged.**

If ordinary metadata forwarding resolves the anomaly everywhere, the practical contribution reduces to an interface-design warning. The theoretical contribution can still survive.

### Cheapest real-data falsification

Start with **CLINC150**, using natural empirical distributions.

1. Define binary targets from the existing intent domains and OOS status.
2. Construct two independently specified evidence views from lexical and character-based features.
3. Fit discrete evidence partitions using training data only.
4. Freeze all target definitions, partitions and observation probabilities before confirmation.
5. Compute exact empirical posterior kernels by conditional resampling within evidence cells.
6. Evaluate weak, strong and provenance-aware observation experiments.
7. Use cross-fitting to avoid evaluating posterior estimates on their own fitting examples.

Evaluate \(p=0.65,0.75,0.85\), with \(0.75\) primary.

**Do not rebalance states, impose anticorrelation, or search confirmation data for favorable feature pairs.**

CORD-v2 and FUNSD provide possible multi-attribute replications, but their small confirmation cohorts make them unsuitable as the principal prevalence study. FSDD can test acoustic views with speaker-clustered reporting.

SD1.5 is unsuitable for establishing exact posterior sampling. It can support a later approximate-renderer extension.

**Preregistered pass gates**

- At least **two independent prespecified target/view families** exhibit simultaneously improved agreement and worse downstream Brier and log-loss.
- Agreement improvement of at least **0.5 pp**.
- Brier deterioration of at least **0.001**.
- Log-loss deterioration of at least **0.002 bits**.
- Multiplicity-adjusted paired confidence intervals exclude zero.
- Provenance removes at least **80%** of the deterioration.
- The effect survives natural frequencies and at least two adjacent observation-mixture values.

Also report the fraction of all prespecified families satisfying the mechanism. Two selected examples alone are insufficient evidence of prevalence.

**Kill the empirical program** if inversions require manufactured anticorrelation, balanced synthetic states or confirmation-set searches.

### Why this ranks first

The counterexample survives exact Bayesian decoding, exact marginal realism, strictly improved factual agreement and even unrestricted downstream classification.

Its deeper research question is substantial:

> Which stochastic reconstruction operators preserve the decision ordering of communication experiments, and how much provenance is sufficient to recover that ordering?

That is a credible 1–2 year theoretical and empirical program.

---

# 3. R3-Cand-3 — Proper scoring versus selective decision risk

**Verdict: KILL**

### Independent mathematical audit

I enumerated every deterministic one-bit encoding, modulo output complementation, and recomputed the exact Bayesian posterior.

| Channel | Encoder | Log-loss, nats | Brier | 50% selective error | Actual execution coverage | Decision cost |
|---|---|---:|---:|---:|---:|---:|
| 0.10 | \(f_S\) | 0.221818 | 0.060417 | 1.3600% | 50.000% | 0.031800 |
| 0.001 | \(f_U\) | 0.195271 | 0.046512 | 4.8999% | **97.904%** | 0.049020 |
| 0.001 | Frozen \(f_S\) | 0.19936 | 0.058770 | 0.0136% | 50.000% | 0.025068 |

The optimal encoder switch is genuine for both scoring rules.

Two qualifications matter.

First, the reported logarithmic losses use natural logarithms. Their corresponding values in bits are 0.320015 and 0.281716.

Second, the clean-channel 50%-coverage result requires randomized tie-breaking within a received-message cell containing 97.904% of the probability mass. The stated threshold policy itself executes on 97.904%.

The decision-cost reversal survives this qualification.

### Fatal two-bit stress test

I exhaustively enumerated two-bit encodings of the same three source states.

| Objective | Error at \(p=0.10\) | Error at \(p=0.001\) |
|---|---:|---:|
| Optimal one-bit log-loss | 1.3600% | 4.8999% |
| Optimal two-bit log-loss | 1.3600% | **0.0136%** |
| Optimal two-bit Brier | 4.9219% | **0.0136%** |

The reversal disappears immediately for both objectives.

Three-bit enumeration also fails to reproduce the original adverse direction.

### Occam's razor

The encoder optimizes a population-wide proper scoring rule, while deployment values one particular operating threshold.

Proper scoring rules integrate performance over decision problems with different cost structures. Improving their aggregate value need not improve a particular operating point. This is closely connected to the established theory of [information and risk for binary experiments](https://jmlr2020.csail.mit.edu/papers/v12/reid11a.html).

The witness deliberately forces a choice between isolating an extremely dangerous minority and preserving a large perfectly safe subset.

One additional bit resolves the conflict.

### Most lethal equal-resource baseline

**The globally optimized decision-cost encoder for the actual deferral cost, with an exact Bayesian receiver.**

For the submitted one-bit source, simply retaining \(f_S\) at the clean channel already reduces cost from 0.049020 to 0.025068.

Calibration cannot recover distinctions discarded by an encoder.

### Cheapest real-data falsification

Use CLINC150 with \(Y\) indicating whether a frozen intent classifier's proposed action is correct. Include genuine OOS examples as failures where appropriate.

Construct eight fixed confidence/evidence strata on training data. Optimize channel-specific encoders for log-loss, Brier and deployment cost. Cross the training and evaluation channel states.

Measure fixed coverage and fixed cost-threshold results separately.

**Reopening gates**

- Both proper objectives exhibit the adverse direction.
- At **two and four bits**, selective error increases at least **2× and 1 pp absolute**.
- Decision cost increases by at least **0.005 absolute**.
- The reversal survives calibrated, continuously valued evidence and a prespecified range of coverage levels from 40–70%.
- A frozen noisy-channel encoder materially repairs the reversal.

Kill if the phenomenon is confined to one-bit encoding or randomized treatment of large tied groups.

**Reason for rejection:** The submitted mathematical example already fails its cheapest capacity-extension test. A larger neural experiment is unwarranted until a stronger witness exists.

---

# 4. R3-Cand-4 — Semantic forgetting under rate doubling

**Verdict: REVISE_AND_DEFER**

### Independent mathematical audit

This proposal has a significant specification defect. Its risk function is never defined.

I enumerated all 256 one-bit maps and all 65,536 two-bit maps, removing message-label permutations during calculation and restoring their multiplicities.

For weighted conditional entropy,

\[
R(M)=
\frac{4H(A\mid M)+3H(B\mid M)+3H(C\mid M)+3H(D\mid M)}{13},
\]

the claims are correct.

| Constraint | Optimal risk | Number of labeled optimal maps |
|---|---:|---:|
| One bit | \(9/13\) | 2 |
| Two bits | \(4/13\) | 24 |
| Two bits preserving \(A\) | \(6/13\) | Multiple |

Every one-bit optimum sends \(A\) up to relabeling. Every two-bit optimum sends \((B,C)\) up to relabeling.

The claimed \(2/13\) gap is exact under this loss.

I also checked the endpoint inequalities for \(a/b=1,2\). Linearity in the weights establishes the claimed strict interior result for conditional entropy.

### Fatal ambiguity under classification error

For ordinary weighted binary Bayes error, my enumeration gives:

| Constraint | Actual optimal risk |
|---|---:|
| One bit | \(31/104=0.298077\) |
| One bit transmitting \(A\) | \(9/26=0.346154\) |
| Two bits | \(2/13=0.153846\) |
| Two bits preserving \(A\) | \(9/52=0.173077\) |

The first headline claim is false under ordinary classification error.

An explicit better one-bit code sends

\[
M=A\land(B\lor C).
\]

It achieves 87.5% accuracy on \(A\) and 62.5% accuracy on each of \(B,C,D\). Its weighted risk is strictly lower than transmitting \(A\) perfectly.

The preservation gap under this alternative loss is \(1/52\), far smaller than \(2/13\).

### Stronger counterexample — block coding

Even under the intended entropy loss, consider two independent source examples and a fixed total budget of two bits.

Send \((B,C)\) for the first example and nothing for the second, following an agreed schedule.

The average loss is

\[
\frac12\left(\frac4{13}+\frac{13}{13}\right)
=\frac{8.5}{13}
<\frac9{13}.
\]

Thus the submitted one-bit optimum fails at the same average rate once ordinary block scheduling is permitted.

This is a serious restriction on the interpretation of the result as a rate-distortion theorem.

### Parity-noise intervention

Assuming the encoder observes \(A,B,C\), while the downstream fact is \(D=B\oplus C\oplus N\), I also enumerated the noisy objective.

| Parity noise | Optimal weighted entropy numerator | \(H(A\mid M)\) |
|---:|---:|---:|
| 0 | 4.0000 | 1 |
| 0.10 | 5.4070 | 1 |
| 0.17 | 5.9731 | 1 |
| 0.18 | 6.0000 | 0 |
| 0.50 | 6.0000 | 0 |

The proposed mechanism-destruction experiment works under that observability assumption.

### Occam's razor

This is a compelling one-shot example of complementarity and non-successive-refinability. However, [Equitz and Cover](https://isl.stanford.edu/~cover/papers/paper94.pdf) already established that successive refinement can fail.

The stronger contribution would be a general theorem about forced erasure of a high-priority attribute, including approximate optimality and block-length dependence.

### Most lethal equal-resource baseline

**An unrestricted blockwise code optimized at the same total rate, including time-sharing, against the best nested progressive block code.**

This baseline already beats the submitted coarse solution.

### Cheapest real-data falsification

CORD-v2 is the best available asset. Its [annotation schema](https://github.com/clovaai/cord) includes discounts, quantities, unit prices, taxes, service charges and total-price fields.

Predefine four natural binary document attributes from those annotations. Use their observed joint frequencies without imposing fair marginals.

For each fixed query-weight configuration, solve the finite partition problem exactly or with certified optimization bounds. Compare one-shot, nested and paired-document codes.

Use a marginal-preserving dependence-destruction control and verify that it actually removes the relevant higher-order interaction.

**Pass gates**

- A high-priority attribute loses at least **20 pp** of predictability under rate doubling.
- Every encoder within **0.5%** of optimum exhibits at least a **10 pp** reduction.
- Progressive preservation incurs at least **0.02 normalized risk**.
- Destroying higher-order dependence removes at least **75%** of the gap.
- The phenomenon survives block length two.

Kill if its existence requires synthetic XOR injection, exact balancing or single-example rate restrictions.

**Asset limitation:** CORD provides 100 confirmation documents. FUNSD provides 50. These support targeted case studies, with limited power for broad prevalence claims. CLINC's hierarchy alone does not supply the required higher-order complementarity.

**Reason for deferral:** The one-shot entropy result is sharp. The missing loss definition and demonstrated block-coding escape prevent advancement in its current form.

---

# 5. R3-Cand-5 — Information arriving too early

**Verdict: KILL**

### Independent mathematical audit

Assuming independent uniform queries and that late information remains available for the final decision, I enumerated all effective early-state functions and late encoders.

| Schedule | \(p=0.25\) | \(p=0.40\) |
|---|---:|---:|
| All early | 75.00% | 75.00% |
| All late | 87.50% | 80.00% |
| Split | **93.75%** | **90.00%** |

All three formulas are correct.

For the split schedule, transmit \(X_1\) early and \(X_2\) late. An error occurs exactly when the second query is selected, its packet is erased and the receiver guesses incorrectly.

\[
P_e=\frac12p\frac12=\frac p4.
\]

The converse is immediate. Conditional on late erasure, the receiver has a one-bit random-access code for two fair bits, whose maximum accuracy is \(3/4\). Otherwise accuracy cannot exceed one.

Hence

\[
P_{\mathrm{correct}}\le (1-p)+\frac34p.
\]

I also checked independent versus common late-packet erasures. The stated all-late optimum holds in both cases for this source.

### Occam's razor

This is the classical two-to-one random-access memory problem with a second observation opportunity.

Moving information past a memory bottleneck helps because otherwise the receiver must discard information before the query becomes known.

The perfect early channel already has zero transmission errors. Forward error correction has nothing to repair.

The cited [robot-agent forgetting paper](https://arxiv.org/abs/2612.41181) concerns stale physical information and changed world states. It provides limited novelty support for this memory-capacity construction.

### Most lethal equal-resource baseline

**An unrestricted optimal static early-state/late-packet encoder with the same persistent-state capacity and total transmitted bits.**

This baseline attains the headline optimum with a trivial systematic split.

No learned communication method, adaptive scheduling or semantic representation is required.

### Cheapest real-data falsification

CORD-v2 can supply naturally occurring multi-field queries. Use four prespecified receipt-field questions, with observed field frequencies retained.

Run exact finite-state optimization under total budgets of two and four bits and persistent memory of one, two and four bits.

Compare delayed-query and early-query conditions and measure the effect of adding one persistent bit.

**Reopening gates**

- At least **5 pp** delayed-transmission advantage at two or more nontrivial budget settings.
- At least **3 pp** advantage after increasing persistent memory by one bit.
- The effect survives naturally correlated fields and nonuniform query frequencies.
- The full result cannot be accounted for by the optimized static memory-allocation model alone.

FSDD contains isolated spoken digits. Concatenating them creates an artificial streaming distribution. It can verify implementation correctness but provides weak evidence for a naturally occurring streaming anomaly.

**Reason for rejection:** The proposed mechanism is already fully explained by a minimal classical memory bound. Neither the mathematical witness nor the supplied assets establish a deeper semantic communication problem.

---

# 6. R3-Cand-6 — Noise-induced redundancy destroys OOD detectability

**Verdict: REVISE_AND_DEFER — Rank 3**

### Independent mathematical audit

I enumerated all 256 deterministic mappings from the four source states to two transmitted bits.

| Crossover | Encoder | ID objective, bits | Conditional Brier objective | ID/OOD TV | Oracle AUROC |
|---:|---|---:|---:|---:|---:|
| 0.05 | Direct | **0.250734** | **0.050087** | 0.648 | 0.824 |
| 0.05 | Repetition | 0.260550 | 0.053243 | 0 | 0.500 |
| 0.15 | Direct | 0.579483 | 0.123467 | 0.392 | 0.696 |
| 0.15 | Repetition | **0.541272** | **0.112570** | 0 | 0.500 |

The optimality claims hold under both stated objectives.

At \(p=0.05\), there are eight globally optimal labeled encoders, equivalent through channel symmetries to direct coding. At \(p=0.15\), there are four equivalent antipodal repetition encoders.

The direct encoder's equal-prior OOD detection error is indeed

\[
(1-0.392)/2=0.304.
\]

### Misleading headline

The statement that raising noise improves ID proper loss is incorrect.

The actual optimal loss changes from

\[
\boxed{0.250734\longrightarrow0.541272}.
\]

It worsens.

The improvement from 0.579483 to 0.541272 compares two encoders at the **same high noise level**.

The valid scientific claim concerns sacrificing OOD distinguishability to reduce ID loss relative to a competing high-noise representation.

### Larger-budget stress test

I extended the exhaustive search through five bits, exploiting coordinate permutations and channel-output complementation to remove equivalent encoders.

| Budget | Optimal ID loss at \(p=0.15\) | ID/OOD TV | Complete collapse? |
|---:|---:|---:|---|
| 2 bits | 0.541272 | 0 | Yes |
| 3 bits | 0.404183 | 0 | Yes |
| 4 bits | 0.307479 | 0.491960 | **No** |
| 5 bits | 0.237984 | 0.491960 | **No** |

The effect survives an additional bit, which is encouraging. It disappears at four.

There is also a damaging near-optimal competitor at two bits. Mapping the four source states to codewords \(00,00,01,11\) gives:

- ID loss of **0.562622**.
- Oracle AUROC of **0.689**.
- TV of **0.28**.

This recovers nearly all of the direct code's OOD discriminability at a relatively modest ID-loss penalty.

### Occam's razor

The constructed OOD distribution changes only the correlation between two variables. Their individual marginals remain identical by design.

An encoder that discards either variable must become blind to the shift. This follows immediately from sufficiency of the retained marginal for distinguishing those two distributions.

Real CLINC OOS utterances can differ in vocabulary, confidence, embedding geometry and predicted-intent frequencies. Exact equality of received distributions is unlikely.

Also, the source in the witness directly observes both semantic variables. A CLINC transmitter does not observe the true intent of an unfamiliar utterance.

### Most lethal equal-resource baseline

**A jointly optimized ID-loss/OOD-detection Pareto encoder, allowing an explicit consistency or risk bit and optimal protection of the remaining bits.**

Give it the same OOS development examples, transmission budget and source-model compute.

The scientific question should be how much ID loss must be paid to preserve OOD detection.

### Cheapest real-data falsification

CLINC150 is the strongest available asset for this candidate.

The [official CLINC release](https://github.com/clinc/oos-eval) contains 15,000 in-scope training examples and 100 OOS training examples. The dossier's 15,095 clean training examples presumably reflect a cleaning step that should be documented.

Use two observable source predictions, such as lexical and character classifiers. Define the primary target as the actual in-scope intent and the corroborating target as an independently generated contextual prediction.

Freeze source models before training communication encoders.

- Compare 8-, 10- and 12-bit codes.
- Evaluate \(p=0.05,0.10,0.15,0.20\).
- Cross encoder-training noise and evaluation noise.
- Measure raw-source, pre-channel, received and reconstructed OOD discrimination.
- Evaluate an oracle likelihood-ratio detector wherever the finite underlying distribution is known.
- Otherwise report held-out detector performance without claiming information-theoretic impossibility.

**Pass gates**

1. Raw-source OOS AUROC at least **0.80**.
2. Low-noise received AUROC at least **0.75**.
3. High-noise adaptation reduces AUROC by at least **0.10**, relative to the frozen low-noise encoder evaluated at identical high noise.
4. High-noise ID loss improves by at least **2%** against that frozen comparator.
5. The OOD loss persists at two adjacent realistic bit budgets.
6. An alternative encoder cannot restore at least 90% of lost discrimination within a **1% ID-loss penalty**.

A claim of complete collapse additionally requires a defensible distributional upper bound. An unsuccessful neural detector does not establish oracle AUROC of 0.5.

**Reason for deferral:** There is a genuine representation-level tradeoff, and the three-bit result strengthens it. The inaccurate headline, engineered shift and four-bit escape make immediate advancement premature.

---

# 7. R3-Cand-7 — Reward curvature changes feedback value

**Verdict: REVISE_AND_DEFER**

### Independent mathematical audit

Under independent fair attributes, hard zero-error certification, and unrestricted deterministic messages, the submitted information bound is sound.

For each coordinate, a certified answer has zero residual conditional entropy. Therefore,

\[
P(D_i=1)\le I(B_i;M).
\]

Independence then gives

\[
\sum_i I(B_i;M)\le I(B^n;M)\le H(M)\le k.
\]

I additionally checked the unrestricted nonlinear partition optimum computationally for source dimensions through four, using subset dynamic programming. The expected number of certifiable coordinates matched \(\min(k,n)\).

For \(n=7,K=4,r=0.75\), the complete allocation frontier is:

| Feedback \(f\) | Forward \(k\) | Optimal completion reward | Gain over open loop |
|---:|---:|---:|---:|
| 0 | 4 | 0.428571 | 0 |
| 1 | 3 | 0.642857 | 0.214286 |
| 2 | 2 | **0.750000** | **0.321429** |
| 3 | 1 | **0.750000** | **0.321429** |
| 4 | 0 | 0 | −0.428571 |

The partial-feedback claim is correct. Two bits suffice, and three bits are equally optimal.

### Two headline corrections

The expression

\[
r\min\left(1,\frac{2^f(K-f)}n\right)
\]

is the **total expected completion reward**.

The feedback gain is

\[
\boxed{
r\left[
\min\left(1,\frac{2^f(K-f)}n\right)
-\min\left(1,\frac Kn\right)
\right].
}
\]

Also, exponential growth applies to the number of addressable candidate groups before saturation. Absolute utility gain is bounded by one.

### Reward curvature is almost tautological here

Let \(U(0)=0,U(1)=t,U(2)=1\).

For every allocation with at least one forward bit, the optimal policy can guarantee one certified attribute. Therefore,

\[
V_t(f)=t+(1-t)V_c(f).
\]

It follows that

\[
\Delta V_t=(1-t)\Delta V_c.
\]

The proposed continuous curvature experiment produces a linear interpolation under the original assumptions. It supplies no additional phase transition.

### Stronger finite-penalty counterexample

I tested a stronger open-loop alternative allowing an answer worth \(+1\) if correct, \(-1\) if wrong, and zero for abstaining, on the surviving candidate.

A seven-coordinate Hamming covering code with 16 reconstruction vectors fits the four-bit budget.

Python enumeration confirmed that 16 of the 128 source vectors are reconstructed perfectly and the remaining 112 have exactly one incorrect coordinate.

Its expected open-loop utility is

\[
0.75\left(1-\frac{2(112)}{128\cdot7}\right)
=0.5625.
\]

This is optimal even allowing coordinate-wise abstentions. For each of the 16 possible decoder descriptions, the aggregate excess score above five across all source vectors is at most two. Summing those bounds gives the same achievable optimum.

Consequently, under this finite-penalty extension:

| Decision model | Open loop | Feedback | Gain |
|---|---:|---:|---:|
| Hard certification | 0.428571 | 0.750000 | 32.14 pp |
| Correct +1, wrong −1 | 0.562500 | 0.750000 | **18.75 pp** |
| Accuracy with guessing | 0.656250 | 0.750000 | **9.375 pp** |

These extensions score completion on the surviving candidate, preserving the original zero reward when no candidate survives.

The advantage survives, but its magnitude is strongly driven by certification requirements.

### Occam's razor

The feedback communicates a receiver-private index to a sender holding a database. This is a classical random-access communication problem.

The saturating reward has been constructed to be trivially achievable with one forward bit. The completion reward introduces the index-dependent bottleneck.

A much stronger contribution would characterize optimal interaction under correlated, uncertain and partially substitutable attributes, where even the saturating task remains nontrivial.

### Most lethal equal-resource baseline

**An unrestricted finite-penalty open-loop vector quantizer optimized over the full joint distribution, including nonlinear covering codes and abstention.**

Systematic uncoded transmission is inadequate once guessing is allowed.

### Cheapest real-data falsification

Use naturally occurring multi-item CORD receipts, with two independently observable item attributes and a fixed item-selection protocol.

- Require seven eligible items for replication of the submitted size.
- Preserve the natural dependence between item attributes.
- Use receipt-level train/confirmation separation.
- Evaluate \(K=4,6,8\).
- Sweep wrong-answer penalties and \(U(1)\).
- Compare against optimized unrestricted open-loop coding.

**Feasibility gate:** At least 50 independent development receipts and 50 independent confirmation receipts must satisfy the prespecified item and attribute requirements. Otherwise the asset is unsuitable for the \(n=7\) claim.

**Pass gates**

- Completion feedback gain of at least **10 pp** at finite wrong-answer penalty one.
- At least **5 pp** gain at a second budget.
- A curvature-dependent allocation change that cannot be explained by the affine interpolation above.
- Partial feedback captures at least **90%** of the full-feedback advantage.
- Positive gain survives naturally correlated attributes and the unrestricted open-loop baseline.

FUNSD question-answer links could provide a secondary index-selection task, but 50 confirmation forms are restrictive. Neither dataset naturally supplies the proposed survivor channel or reliable semantic certification.

**Reason for deferral:** The information bound is legitimate and the finite-penalty advantage survives. The reward contrast is too engineered to justify advancement without a nontrivial extension.

---

# Cross-candidate asset audit

The available datasets impose stronger limitations than most proposals acknowledge.

| Asset | Genuine strengths | Invalid or weak extrapolations |
|---|---|---|
| **CLINC150** | Real OOS, classification reliability, lexical evidence, domain labels | Independent sensors, true semantic variables observable to transmitter, naturally independent modalities |
| **FSDD** | Acoustic views and controlled degradation | Natural multi-digit streams, broad speaker-generalization claims with two confirmation speakers |
| **CORD-v2** | Real field relationships, monetary structure, repeated items | Guaranteed parity-like complementarity, seven independent objects per receipt |
| **FUNSD** | Structured document relationships and linked fields | Large-scale population estimates, independent question-answer pairs within a form |
| **DINOv2-wReg-B** | Frozen visual features | Exact posterior inference, calibrated fact certification, ground-truth field extraction |
| **SD1.5 fp16** | Approximate stochastic image reconstruction | Exact conditional sampling, guaranteed semantic preservation or exact empirical realism |

The public descriptions confirm that [FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset) consists of isolated digit recordings from six speakers, [FUNSD](https://guillaumejaume.github.io/FUNSD/) contains 199 annotated forms, and [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) provides structured receipt annotations. The dossier's locked split conventions should remain unchanged.

## Shared confirmation rules

I recommend applying the following rules to every surviving experiment.

- Freeze models, operating points, evidence partitions and outcome definitions on development data.
- Preserve natural confirmation-set frequencies.
- Integrate finite-channel outcomes analytically wherever possible.
- Bootstrap independent source examples, with documents and speakers treated as clusters.
- Never count random channel draws, posterior samples or fields from the same document as independent source examples.
- Correct for the number of prespecified anomaly searches.
- Report uncertainty on effect sizes and explicitly test equivalence claims.
- Treat insufficient confirmation power as inconclusive.
- Charge all communication, metadata, feedback, verification and persistent-state resources consistently.

The proposed pass thresholds are adversarial review criteria selected for this audit. They are not measured experimental results.

---

# Final funding recommendation

| Criterion | Cand-2 | Cand-1 |
|---|---:|---:|
| Mathematical sharpness | 10/10 | 8/10 |
| Mechanism survival potential | 6/10 | 7/10 |
| Three-minute explainability | 9/10 | 10/10 |
| 1–2 year research depth | 10/10 | 8/10 |
| **Total** | **35/40** | **33/40** |

## First priority — R3-Cand-2

The sharpest scientific question concerns how posterior rendering changes downstream decision informativeness. It survives the strongest decoder objection and produces an additional classification-error reversal.

**First experiment:** Measure naturally occurring negative predictive alignment and exact empirical reconstruction inversions on CLINC150 before spending resources on generative image models.

## Second priority — R3-Cand-1

The most immediately actionable question concerns communication that reveals when additional evidence is valuable, even when it leaves the current classification decision unchanged.

**First experiment:** Test the verification hump with imperfect, correlated models and an optimized static deferral baseline.

## Reserve candidate — R3-Cand-6

Require a corrected headline and a stronger rate-versus-OOD preservation frontier before allocating an experimental slot.

**Bottom line:** Candidates 2 and 1 deserve controlled falsification experiments. Candidate 2 has the highest theoretical ceiling. Candidate 1 has the clearest path to a convincing practical demonstration. The remaining five have substantial unresolved problems that can be investigated through cheaper mathematical revisions before committing significant experimental resources.