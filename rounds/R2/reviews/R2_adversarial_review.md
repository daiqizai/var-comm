# Round 2 — Blind adversarial review

**Recommendation: advance four candidates to tightly gated falsification experiments.** Two have particularly strong scientific potential. None currently establishes a publishable empirical contribution.

The most consequential finding is that **R2-Cand-3 survives its strongest one-shot information-matching objection, despite an incorrect analytical witness.** Its behavior becomes substantially more interesting under joint two-symbol coding. Conversely, R2-Cand-6’s claimed dependence-only witness does not satisfy its own premise.

## 1. Decision summary

| Rank | Candidate | Verdict | Principal reason |
|---:|---|---|---|
| **1** | R2-Cand-3 | **ADVANCE_TO_EXP** | Corrected dual crossover survives source-specific information matching. Short-block coding produces informative counterexamples. |
| **2** | R2-Cand-1 | **ADVANCE_TO_EXP** | Exact codebook enumeration confirms the reversal. Real confusion geometry versus ordinary unequal protection is decisively testable. |
| **3** | R2-Cand-4 | **ADVANCE_TO_EXP** | Clean causal intervention on arrival time, with a substantial risk that ordinary speculative execution eliminates the advantage. |
| **4** | R2-Cand-5 | **ADVANCE_TO_EXP** | Strong falsification design separating verification overfitting from generator quality. Practical communication value remains doubtful. |
| — | R2-Cand-2 | **REVISE_AND_DEFER** | Automated psychoacoustic scoring cannot independently establish the claimed human preference reversal. |
| — | R2-Cand-6 | **KILL** | Confounded analytical witness, strong existing conformal machinery, and insufficiently differentiated contribution. |
| — | R2-Cand-7 | **REVISE_AND_DEFER** | Interesting identifiability problem, but the proposed real-data experiment lacks demonstrated counterfactual ground truth. |

### Audit scope

I independently recomputed the analytical examples and performed small exhaustive numerical experiments using the available CPU environment. These include unrestricted codebook enumeration for Candidate 1, constrained decoder optimization and two-symbol encoder enumeration for Candidate 3, and schedule enumeration for Candidate 4.

The review directory is empty. I could not independently locate the dossier’s model and dataset caches in the accessible locations, and the environment has no functioning NVIDIA device. Accordingly, **the numerical results below are analytical or small-scale computational checks. No real-data or GPU performance results are claimed.** I treat the listed assets as available to the subsequent experimental team, conditional on an initial accessibility check.

The quantitative gates below are reviewer-proposed preregistration thresholds. They are deliberately demanding.

---

# 2. Individual candidate reviews

## R2-Cand-1 — Confusion-aware semantic packet fragmentation

**Verdict — ADVANCE_TO_EXP · Rank 2**

### 1. Simpler competing explanation

This may be ordinary unequal error protection applied to an unusually favorable four-class source.

The heavily skewed confusion distribution practically advertises which binary partition should be duplicated. The proposed semantic code could simply be the classical solution to a weighted multiple-description index-assignment problem. Multiple-description coding with decoder-only side information substantially predates this proposal. [Relevant prior work](https://new.eurasip.org/Proceedings/Eusipco/Eusipco2008/papers/1569102192.pdf)

Nevertheless, the witness withstands an important check.

I enumerated all \(8^4=4096\) deterministic mappings from four labels to three transmitted bits, exploiting bit-complement symmetry to evaluate 512 representatives. I assumed symmetric confusion pairs within each type and exchangeable packet positions.

| Code | Regime I ambiguity | Regime II ambiguity |
|---|---:|---:|
| AAA | 16.00% | 37.00% |
| ABC | 16.67% | **25.00%** |
| AAB | **11.00%** | 29.00% |
| Unrestricted optimum | **11.00%** | **25.00%** |

The reversal is real, and both winning designs are globally optimal for their respective toy regimes.

**The remaining scientific question is whether real confusion geometry creates a useful advantage beyond conventional source-aware redundancy allocation.**

The prediction-set bound also requires caution. At nonzero allowable miscoverage, a lower bound alone does not establish strict superiority between optimally calibrated decoders. Both sides require their actual risk–set-size frontiers.

### 2. Most lethal baseline

**Unrestricted optimal fixed-length multiple-description codebook with optimal side-information decoding.**

Give it precisely the same training confusion distribution, channel law, packet alphabet and decoder observations. Include arbitrary non-linear label assignments.

The proposed method cannot outperform this optimum. Its scientific value must come from explaining its structure, deriving a tractable approximation, or showing why conventional MDS and UEP families systematically fail.

### 3. Cheapest falsification experiment

Start with FSDD and a ten-digit classifier trained without test-speaker leakage.

- Generate receiver degradation using independently controlled noise, filtering and temporal occlusion.
- Estimate the confusion geometry exclusively from development predictions.
- Use three two-bit packets. A \([3,2]\) MDS construction over \(\mathrm{GF}(4)\) accommodates the ten labels.
- Evaluate both erasure regimes by exact mask averaging on identical examples.
- Optimize the MDS label assignment, ordinary UEP allocation and unrestricted codebook separately.
- Permute the training confusion geometry while keeping the actual test geometry fixed. Consistently relabeling both training and test would be a meaningless negative control.
- Measure ambiguity, realized miscoverage and expected prediction-set size.

**Pass gates**

- At least **3 percentage points** absolute ambiguity reduction versus optimized MDS in Regime I.
- At least **1.5 points** advantage for MDS over the Regime-I-winning code in Regime II.
- At least **2 points** improvement over conventional optimized UEP in Regime I.
- Geometry permutation removes at least **70% of the gain**.
- The reversal survives on at least four of six held-out speakers and survives matched-coverage evaluation.

**Kill gates**

- Ordinary UEP comes within 0.5 points of the proposed method throughout.
- The gain survives geometry destruction.
- The reversal requires selecting favorable label subsets or manually constructing the receiver’s confusion pairs.
- The reported advantage disappears after optimal decoder calibration.

### 4. Data and feasibility audit

**Immediately feasible with the stated assets.** FSDD provides six speakers and 3,000 recorded digits at 8 kHz. [Official dataset](https://github.com/Jakobovski/free-spoken-digit-dataset)

The initial experiment needs neither diffusion nor large visual models. Its primary limitation is speaker diversity. Six speakers cannot establish broad population robustness.

FUNSD is unnecessary for the first experiment. Introducing document processing before establishing the real-audio reversal would obscure the mechanism.

**Three-minute explanation:** With the same average number of arriving packets, the best information to duplicate depends on which labels the receiver already struggles to distinguish.

---

## R2-Cand-2 — The missing auditory masker

**Verdict — REVISE_AND_DEFER**

### 1. Simpler competing explanation

The proposed distortion formula already encodes the desired answer. Using that formula to discover a ranking reversal essentially verifies the arithmetic of the chosen perceptual model.

The witness is numerically correct. Its evidentiary value is limited.

A real observed reversal could instead result from:

- Abrupt waveform discontinuity at the packet boundary.
- Changes in playback loudness or spectral normalization.
- Codec predictor-state contamination.
- PLC introducing competing artifacts.
- The inability of a speech recognizer to distinguish masking from missing phonetic context.

An automated forward-masking model cannot establish that listeners prefer the supposedly improved reconstruction.

### 2. Most lethal baseline

**Equal-total-rate forward FEC protecting the preceding masker-bearing packet, with an ordinary fixed perceptual quantizer for the current packet.**

Charge all redundancy and any ACK overhead. Give both systems the same playback delay and codec state.

If protecting the preceding audio eliminates most of the adaptive selector’s benefit, the proposed architecture has little communication value even if the perceptual effect exists.

### 3. Cheapest falsification experiment

A useful preliminary study can run without listeners, provided it is explicitly labeled a psychoacoustic-model study.

Construct matched waveform triplets containing:

1. A real preceding masker.
2. A common short boundary segment.
3. Two frozen, equal-rate candidate reconstructions of the same target.

Manipulate only the earlier masker’s spectrum and temporal separation. Compare matched-band masking, mismatched-band masking, silence and PLC.

Verify bit-for-bit identity of each target waveform across history conditions. Test gaps of 5, 20, 50, 100 and 200 ms, with independent scoring models and fixed playback levels.

**Preliminary pass gates**

- At least **15%** of preregistered natural transitions show a preference reversal under two independently implemented masking models.
- At least **70% agreement** between those models on reversal direction.
- At least **75% attenuation** of the effect at long gaps or under frequency mismatch.
- The effect remains after enforcing identical waveform boundaries.

**Definitive pass gate**

A blinded, randomized listening experiment must establish a history-by-reconstruction interaction of at least **15 percentage points** in preference, with a confidence interval excluding zero and the predicted temporal and spectral controls.

**Kill gates**

- Reversals disappear after boundary matching.
- Results depend on the particular scoring model used to select the candidate waveforms.
- Performance improves solely through preserving codec state.
- Equal-rate forward FEC dominates conditional selection across practically relevant loss rates.

### 4. Data and feasibility audit

FSDD can support a preliminary search for suitable transitions. Its short isolated utterances and 8 kHz sampling limit the acoustic phenomena available.

The decisive missing asset is **human listeners**. Frozen speech encoders, spectral losses and psychoacoustic models offer complementary evidence, but cannot verify subjective preference.

Do not promote an FSDD-only proxy experiment into a perceptual communication paper. Reserve this candidate for a cycle with listening-test access.

---

## R2-Cand-3 — Hard erasures versus soft evidence under realism constraints

**Verdict — ADVANCE_TO_EXP · Rank 1**

### 1. Simpler competing explanation

Equal symmetric channel capacity leaves unequal mutual information about a biased source.

At \(p=0.20\), the proposed channels actually supply:

\[
I_H(F;Z)=0.398419,\qquad
I_S(F;Z)=0.375248\text{ bits}.
\]

The hard interface has more source-specific information. A comparison that ignores this difference invites rejection.

There is a second objection. The proposed factual-prevalence constraint is a marginal output-distribution constraint. It permits decoders that achieve realism through randomized factual hallucination. That distinction must be explicit.

### Independent analytical audit

I solved the constrained binary decision problem by ordering observations according to their posterior probability and optimizing randomized output decisions.

**Two corrections are necessary.**

First, at \(p=0.20\), the correct soft-interface distortion is

\[
D_S^*(0.2,\delta)
=
0.11034483
-
0.17241379\min(\delta,0.06).
\]

The unconstrained MAP decision outputs a positive fact with probability \(0.26\). Therefore the realism constraint ceases to bind at \(\delta=0.06\), not \(0.09\).

The corrected capacity-matched crossover is

\[
\boxed{\delta^\star=0.072330}.
\]

Second, the stated exact-realism formula for the soft interface is piecewise. For \(0<p\leq 0.5\),

\[
D_S^*(p,0)=
2p(1-p)
\begin{cases}
\dfrac{0.05}{0.05+0.90p},&p<1/22,\\[5pt]
\dfrac{0.10}{0.15+0.70p},&p\geq1/22.
\end{cases}
\]

The originally stated prevalence crossover near \(0.1045\) remains valid.

### The strongest objection does not kill the one-shot effect

Set

\[
\epsilon_{\mathrm{MI}}(p)
=1-\frac{I_S(F;Z)}{h_2(p)}
\]

to match the source-specific mutual information of the two interfaces for direct binary transmission.

The corrected results are:

| Comparison | Capacity matched | Source MI matched |
|---|---:|---:|
| Prevalence crossover, \(\delta=0\) | 0.104507 | **0.039802** |
| Tolerance crossover, \(p=0.20\) | 0.072330 | **0.089448** |
| Hard error at \(p=.20,\delta=0\) | 14.340% | 15.367% |
| Soft error at \(p=.20,\delta=0\) | 11.034% | 11.034% |
| Hard error at \(p=.20,\delta=.10\) | 8.962% | 9.604% |
| Soft error at \(p=.20,\delta=.10\) | 10.000% | 10.000% |

**Both reversals survive.** The information-matched relaxed-realism advantage is only 0.396 percentage points, however. This is a fragile quantitative effect.

The distinction between information ordering and decision-theoretic ordering is established theory. The contribution must be a characterization of when the realism constraint changes interface preference. [Blackwell-order background](https://arxiv.org/abs/1701.07602)

### 2. Most lethal baseline

**Optimized short-block joint source–channel coding with an optimal randomized, joint-realism-constrained decoder.**

This baseline should optimize the encoder too. Applying an arbitrary conventional FEC code to the two channels would be substantially weaker.

Both interfaces must receive equal channel uses, identical access to channel-state information, and equivalent reliability-tag accounting. If the reliability tag requires separately transmitted bits, those bits must be charged.

### 3. Cheapest falsification experiment

I additionally ran a two-symbol version of this baseline.

The source consists of two independent Bernoulli facts. The objective is mean per-fact Hamming distortion. The realism constraint is total variation between the complete two-fact output distribution and the true joint distribution.

I enumerated all 256 deterministic two-bit encoder mappings, reducing them by channel symmetry, and optimized each stochastic decoder as a minimum-cost flow problem.

#### Independently computed two-symbol results

These use the original capacity-matched channels.

| \(p\) | Joint TV tolerance | Optimal hard error | Optimal soft error | Winner |
|---:|---:|---:|---:|---|
| 0.02 | 0 | **1.757%** | 2.122% | Hard |
| 0.20 | 0 | 14.340% | **10.931%** | Soft |
| 0.20 | 0.10 | 10.505% | **9.879%** | Soft |
| 0.20 | 0.15 | **9.005%** | 9.879% | Hard |

The reversal survives in this extension, but the boundary moves substantially. At \(\delta=.10\), the winning interface changes relative to the one-shot example.

A further warning emerged when matching actual block mutual information for a fixed non-injective encoder. The encoder mapping \(00,01,10,11\) to \(00,01,11,11\) eliminated the hard interface's rare-source advantage at \(p=.02\). Encoder choice materially affects the conclusion.

These calculations establish a promising research question about finite-block behavior. They do not establish invariance under arbitrary coding.

**Pass gates**

- Reproduce the corrected one-shot results to numerical tolerance \(10^{-6}\).
- Demonstrate both sign changes under source-information matching, with at least **0.25 percentage points** of separation at preregistered operating points.
- Demonstrate a nonempty reversal region under optimized two- and four-symbol coding.
- Identify how the reversal boundary depends on the joint realism constraint and source correlations.
- Preserve the qualitative phenomenon under at least one empirical multi-attribute source distribution.

**Kill gates**

- Matching actual block mutual information removes the phenomenon for all optimized short-block settings.
- The effect requires an uncharged reliability channel.
- Every practically relevant reversal disappears under modest changes to the realism objective.
- The supposed result reduces entirely to comparing an information-richer channel with an information-poorer channel.

### 4. Data and feasibility audit

**The decisive first experiment requires no new data.** This is its major advantage.

Use exact optimization before involving any generative model. Subsequently estimate structured attribute distributions from CORD-v2 or FUNSD, including missing fields and correlations.

Frozen SD1.5 introduces unnecessary decoder error at this stage. FSDD-derived binary attributes would be acceptable only as secondary diagnostics.

**Three-minute explanation:** Two channels can reveal the same amount of information yet differ in which mistakes they make. Requiring generated facts to occur at realistic frequencies changes which channel is preferable.

---

## R2-Cand-4 — Speculative execution under delayed action delivery

**Verdict — ADVANCE_TO_EXP · Rank 3**

### 1. Simpler competing explanation

This is potentially an ordinary stochastic scheduling problem with artificially indivisible computation.

The witness assumes that partial work on an incorrect action has no value, that action-specific computations cannot share intermediate states, and that an incomplete trajectory has zero utility.

Every one of those assumptions is questionable for diffusion and world models.

I enumerated the possible useful first-four-slot allocations, granting an optimal additional speculative step when the packet has not arrived.

| First-four-slot allocation | Early success | Late success |
|---|---:|---:|
| (1,1,1,1) | 100% | 25% |
| (2,1,1,0) | 75% | 50% |
| (2,2,0,0) | 50% | 50% |
| (3,1,0,0) | 50% | 50% |

The crossing at \(p=.5\) is correct.

**The advertised 75% versus 62.5% gain needs an additional information assumption.** It holds, for example, when equally frequent early-only and late-only regimes are identifiable before scheduling. With one common \(p=.5\) and no predictive regime information, both leading allocations achieve 62.5%.

The real experiment must separate the value of knowing the delay distribution from the value of reacting to an already observed non-arrival.

### 2. Most lethal baseline

**Single-path speculative execution with shared precomputation and optimal late-arrival state correction.**

Allow this baseline to choose its initial speculative action, cache action-independent computation, reuse intermediate states and spend all remaining compute correcting the trajectory.

Charge correction, caching and verification against the same resource and deadline budgets.

### 3. Cheapest falsification experiment

Use a controllable sequential model with four alternative actions and identical starting states.

For each initial state, replay the same action and random seed across early and late delivery schedules. Measure actual completion latency and final task utility.

Implement:

- Exact dynamic programming over legal schedules.
- The best static anytime ordering, including continuation after non-arrival.
- The strongest single-path correction baseline.
- Measured batch sizes 1, 2 and 4.

Use a continuous utility relative to an authoritative action-conditioned reference alongside deadline success. A binary completion indicator alone unfairly privileges the analytical construction.

**Pass gates**

- Wide scheduling beats deep scheduling by at least **5 percentage points** in the early regime.
- Deep scheduling beats wide scheduling by at least **5 points** in the late regime.
- A delay-informed policy beats the best fixed anytime policy by at least **5 points** under genuinely available delay forecasts.
- It also beats the optimized single-path correction baseline by at least **3 points**.
- The reversal survives measured GPU batching and appears in continuous task quality.

**Kill gates**

- The effect disappears after action-independent precomputation.
- Single-path correction comes within 1 point throughout.
- Benefits require knowledge of the realized future arrival time.
- The reversal exists exclusively under an all-or-nothing deadline metric.
- Parallel batching makes additional action branches effectively free within the deadline.

### 4. Data and feasibility audit

A large video dataset is unnecessary for the scheduling hypothesis.

A controllable sequential simulator or frozen conditional rollout model is sufficient for the first test. SD1.5 can provide a secondary latency measurement if genuinely distinct action-conditioned denoising trajectories are available.

**Do not present ordinary text-prompt switching as evidence about physical world-model control.** It supports a narrower claim about conditional sequential generation.

An actual accessible GPU is necessary before drawing deployment conclusions. The A800 latency measurements asserted as feasible in the dossier remain unverified here.

**Three-minute explanation:** The packet may arrive correctly and still arrive too late to finish computing the result. The expected arrival time determines which possible actions deserve speculative computation.

---

## R2-Cand-5 — Randomized verification sketches and generator overfitting

**Verdict — ADVANCE_TO_EXP · Rank 4**

### 1. Simpler competing explanation

This may be a standard winner’s curse applied to noisy candidate scores.

If the generator proposes more candidates, an imperfect evaluator increasingly selects candidates with favorable evaluation noise. That phenomenon is generic.

There is also a distinction between searching a fixed candidate pool and generating candidates adaptively from sketch feedback. The former is multiple-comparison selection. The latter raises stronger adaptive-data-analysis questions. Existing work already establishes serious limitations of linear sketches under adaptive queries. [Hardt and Woodruff](https://arxiv.org/abs/1211.1056)

The proposed false-acceptance formula requires independence or an equivalent conditional structure. Orthogonality to the residual alone does not supply independence among arbitrary candidate projections.

A concrete special case illustrates the danger. For disjoint coordinate edits, independent random-sign rows and a strict false-acceptance threshold corresponding to empirical correlation greater than \(1/2\), I obtain:

| Received rows | False acceptance, \(K=1\) | False acceptance, \(K=256\) |
|---:|---:|---:|
| 16 | 1.064% | 93.525% |
| 32 | 0.105% | 23.605% |
| 64 | 0.0012% | 0.311% |

The analytical mechanism is plausible. Whether realistic candidate repairs possess sufficient independent diversity is unresolved.

### 2. Most lethal baseline

**Equal-bit learned or PCA-based direct feature vector quantization with decoder-side information.**

The encoder observes the clean feature and transmits its quantized representation. The receiver uses its local reference to infer repair quality.

Do not give the baseline access to the receiver’s unknown residual. If the transmitter lacks \(b\), an explicitly transmitted encoding of \(x-b\) is inadmissible unless \(b\) can be reconstructed from shared information.

Charge feature normalization, quantization scales, codebook indices, protection bits and any non-shared random seed.

### 3. Cheapest falsification experiment

Use real FUNSD document patches and frozen DINO features. Construct receiver drift through controlled packet omission and locally plausible patch substitutions.

Generate the full 256-candidate pool independently of the transmitted sketch. Evaluate nested prefixes of size \(1,4,16,64,256\).

For each pool, record:

- True best available repair.
- True distortion of the sketch-selected repair.
- False acceptance of harmful repairs.
- Estimated versus realized improvement.
- Candidate correlation and effective diversity.
- Direct VQ baseline performance.

Keep the candidate pool and generator compute identical across verification methods. For split verification, use part of the same total sketch budget to nominate a single candidate and validate it using untouched rows.

**Pass gates**

- Oracle best-candidate distortion improves with increasing \(K\), while realized sketch-selected distortion worsens by at least **5% relative** over a preregistered interval.
- The false-acceptance rate increases by at least **10 percentage points**.
- Independent validation or multiplicity correction removes at least **50%** of that degradation at fixed total bits.
- Increasing received verification rate predictably moves the useful search limit.
- The corrected sketch method beats direct VQ by at least **3% relative distortion** in at least two adjacent rate conditions.

**Kill gates**

- Candidate correlations eliminate the effect on natural repair pools.
- Only artificially orthogonal harmful edits produce degradation.
- Direct feature transmission dominates at every rate.
- A zero-bit receiver confidence score matches the proposed verifier.
- The effect appears only in DINO distance, with no independent content-level improvement.

### 4. Data and feasibility audit

FUNSD and the stated DINO model are sufficient for a first experiment. Use retrieval-based candidate repairs before invoking expensive diffusion.

The official FUNSD corpus contains 199 annotated forms. Treating its patches as thousands of independent documents would materially inflate significance. [FUNSD dataset](https://guillaumejaume.github.io/FUNSD/)

A document-level bootstrap and held-out document split are mandatory. An independent OCR or labeled-field check is needed before describing feature preservation as factual preservation.

FSDD spectrograms are a weak fallback because frozen natural-image features have no established factual interpretation for digit acoustics.

**Three-minute explanation:** A receiver that searches through more possible repairs can become less accurate because it learns to exploit mistakes in the small verification message.

---

## R2-Cand-6 — Counterfactual channel-replay conformal prediction

**Verdict — KILL**

### 1. Simpler competing explanation

The analytical witness changes marginal accuracy while claiming a pure dependence shift.

Let \(E_i\) denote an error on field \(i\). Necessarily,

\[
P\left(\bigcup_{i=1}^{4}E_i\right)
\geq \max_i P(E_i).
\]

If every field has 4% marginal error, simultaneous message error cannot be 2%.

In the proposed fresh regime, resolving the separate-error mode reduces each field's unconditional error from 4% to 2%. The remaining uncertain fields can retain 96% confidence, but the population of uncertain fields has changed.

| Quantity | Stale | Fresh as proposed |
|---|---:|---:|
| Unconditional per-field error | 4% | 2% |
| Complete-message error | 10% | 2% |
| Identical marginal error? | | **No** |

The misleading comparison is central to the proposal.

A valid dependence-only witness is easy to construct.

- Regime A has a 4% probability of all four fields failing together.
- Regime B has a 16% probability of exactly one uniformly selected field failing.

Both regimes have 4% per-field error. Their complete-message errors are 4% and 16%.

That repaired example demonstrates an elementary property of dependent events. It still leaves the proposed calibration method competing with established missingness-conditional conformal prediction.

Zaffran et al. already develop missing-data augmentation for conformal validity conditional on missingness patterns, including the problem of inadequate calibration by pattern size. [ICML 2023](https://proceedings.mlr.press/v202/zaffran23a.html)

### 2. Most lethal baseline

**Missingness-pattern conditional conformal prediction using complete calibration examples with the target observation pattern imposed before scoring.**

Use the maximum field nonconformity score to obtain simultaneous coverage.

This baseline potentially reproduces the proposed algorithm almost exactly. Renaming the missingness pattern a channel trace does not establish a new statistical contribution.

### 3. Cheapest falsification experiment

Before processing a single receipt, implement the corrected synthetic 4% versus 16% construction.

Then evaluate the proposed replay procedure against the established mask-conditional method on identical examples and traces.

The validity argument must explicitly establish conditional exchangeability:

\[
(X_1,Y_1),\ldots,(X_n,Y_n),(X_*,Y_*)
\mid M_*=m.
\]

This does not follow from unrestricted non-exchangeability of the deployment channel. Source-dependent scheduling, packet lengths, content-adaptive transmission or channel conditions correlated with source identity can break the argument.

**Reopening gates**

- Matched per-field error within **0.25 percentage points** across regimes.
- At least **5 points** difference in simultaneous error after matching the complete confidence distribution and field availability.
- At least **15% smaller prediction sets** than the strongest existing mask-conditional method at equivalent simultaneous coverage.
- A formal validity result for a delivery process outside the assumptions handled by existing missing-data methods.

**Kill gates**

- Replay and the established conditional conformal procedure produce identical quantiles.
- Conditioning on the number and identities of uncertain fields absorbs the gain.
- Validity requires an independence assumption omitted from the proposed claim.
- The alleged effect disappears after matching unconditional field errors.

### 4. Data and feasibility audit

CORD-v2 is the appropriate primary source. Its public training split contains 800 examples, and its receipt structure supports multiple fields. [CORD-v2 dataset](https://huggingface.co/datasets/naver-clova-ix/cord-v2)

However, fine-grained conditional coverage estimates quickly become underpowered. Replaying one document under hundreds of masks does not create hundreds of independent documents.

FUNSD lacks a uniform four-field receipt schema. Artificially concatenated FSDD digits would manufacture much of the dependence structure under investigation.

**Reason for rejection:** The witness is defective, the broad validity claim is underspecified, and the strongest prior-art baseline may already implement the proposed operation. This is the least attractive allocation of experimental resources.

---

## R2-Cand-7 — Counterfactual coupling compression

**Verdict — REVISE_AND_DEFER**

### 1. Simpler competing explanation

The proposal may reduce to ordinary representation learning with an additional supervised relational target.

If one encoder is trained to preserve the variable needed for future light-response differences and another is trained only on marginal reconstruction, superior relational performance is unsurprising.

The analytical witness also mixes distinct loss functions.

For independent fair \(U,V\) and a one-bit message \(M\),

\[
I(U;M)+I(V;M)\leq I(U,V;M)\leq1.
\]

Consequently,

\[
\frac{H(U\mid M)+H(V\mid M)}2\geq0.5
\]

bits of average relational log-loss across the two equally likely mechanisms.

That lower bound is valid under the specified independence and mechanism-uncertainty assumptions.

However, transmitting \(U\) gives zero classification error under Mechanism A and 0.5 classification error under Mechanism B. The average is **0.25 classification error**, which differs from the 0.5-bit log-loss bound.

The witness must specify which metric and which mechanism distribution are being evaluated.

Moreover, matching single-action marginals does not identify counterfactual coupling. The proposal needs independent grounds for selecting the true joint distribution across interventions.

### 2. Most lethal baseline

**Equal-rate direct geometry, material or action-response attribute coding.**

Allow a standard bottleneck to encode normals, reflectance or a compact response basis estimated from the same paired training observations.

Apply identical decoder architecture, supervision access, optimization effort and bit accounting. If direct physical representation coding captures the relationships, the new compression objective has little independent value.

### 3. Cheapest falsification experiment

First construct a small controlled renderer with a physically meaningful shared latent nuisance.

For every object and nuisance realization, generate outcomes under multiple actions. Create a second dataset by independently shuffling nuisance realizations within the same object and action strata.

This yields a genuine marginal-preserving coupling intervention.

Train equal-rate bottlenecks using:

- Paired relational supervision.
- Conditionally shuffled supervision.
- Direct physical-attribute coding.

Hold out entire objects.

**Pass gates**

- Single-action reconstruction differs by less than **1% relative** between paired and shuffled training.
- Single-action log-loss differs by less than **0.01 bits**.
- Paired supervision reduces held-out relational error by at least **20% relative**.
- Direct geometry or attribute coding does not recover more than **80%** of the relational improvement at the same rate.
- The effect transfers to independently captured real intervention data.

**Kill gates**

- Ordinary multi-view reconstruction or direct physical coding matches the proposed method.
- Shuffling changes single-action conditional distributions.
- The apparent relational advantage results from identity leakage.
- Effects depend entirely on decoding with a conveniently shared random seed.

### 4. Data and feasibility audit

This proposal requires new experimental assets.

The MIT Multi-Illumination dataset provides more than 1,000 scenes photographed under 25 lighting conditions. Its official interface permits downloading individual scenes, so a full tens-of-gigabytes download is unnecessary for feasibility screening. [MIT dataset](https://projects.csail.mit.edu/illumination/)

COIL-100 provides controlled object viewpoints and is another potential screening resource. [Columbia COIL-100](https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php)

Neither dataset automatically supplies repeated, independently varied shared-nuisance realizations conditional on the same underlying scene. That property requires verification or additional controlled capture.

FSDD, CORD-v2 and FUNSD cannot substitute for this missing experimental structure. SD1.5-generated intervention pairs could demonstrate a simulator-dependent phenomenon, with no independent evidence that the learned coupling is physically correct.

The conceptual question deserves preservation. The proposed empirical route needs redesign.

---

# 3. Final survivor ranking

Scores are reviewer judgments on a five-point scale. They prioritize informative mechanisms and concise scientific communication.

| Rank | Candidate | Scientific sharpness | Mechanism distinguishability | Informative negative result | 3-minute explainability |
|---:|---|---:|---:|---:|---:|
| **1** | R2-Cand-3 | 5 | 5 | 5 | 4 |
| **2** | R2-Cand-1 | 4.5 | 5 | 4.5 | 5 |
| **3** | R2-Cand-4 | 4 | 4.5 | 4.5 | 5 |
| **4** | R2-Cand-5 | 4 | 4 | 4.5 | 5 |

## 4. Recommended experimental release order

| Priority | Candidate | First authorized experiment | Immediate stopping condition |
|---:|---|---|---|
| 1 | Cand-3 | Exact finite-block optimization, information matching and joint realism | Reversal disappears throughout the fair short-block region |
| 2 | Cand-1 | FSDD confusion geometry and unrestricted codebook comparison | Conventional UEP captures essentially all gains |
| 3 | Cand-4 | Sequential rollout timing with state reuse and delay forecasts | Corrected single-path execution eliminates the reversal |
| 4 | Cand-5 | Frozen-feature retrieval pools and exact-rate VQ comparison | Direct VQ dominates every useful operating point |

Across all four experiments, lock the source splits, channel distributions, resource accounting, primary metrics and stopping gates before running the main evaluation. Report paired uncertainty intervals using independent source units. Repeated masks, patches and candidate seeds must remain grouped with their originating example.

**Final assessment:** Candidate 3 offers the strongest theoretical investigation, especially because the corrected short-block results expose a genuine boundary of the claimed mechanism. Candidate 1 offers the cleanest immediate real-data falsification. Candidate 4 has the clearest systems narrative. Candidate 5 deserves a small experimental allocation, conditional on surviving direct feature coding.

If only two experimental slots are available, allocate them to **R2-Cand-3 and R2-Cand-1**.