# R21-REV — Cycle 6 · Round 1

## Executive verdict

**ADVANCE 1 · DEFER 2 · KILL 4**

Only **Blind-3** earns a fail-fast experiment. Its proposed state intervention can distinguish recurrent contamination from ordinary packet-loss distortion. Its most dangerous competitor costs zero transmitted bits and approximately one line of decoder logic.

**Review boundary:** I used only the supplied dossier and in-memory calculations. No repository, files, datasets, models, external papers, or history were accessed. No Git commands were executed. The 2026 literature assessment is necessarily limited to the disclosed descriptions. Claims requiring independent full-text verification remain unverified.

**Locked confirmation holdouts accessed: `0/18`. GPU budget consumed: `0.00` minutes.**

## 1. Comparative scorecard

| Rank | Candidate | Novelty /10 | Mechanistic cleanliness /10 | Hostile-baseline survival /10 | Feasibility & PhD value /10 | Total /40 | Verdict |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | Blind-3 | 7 | 8 | 4 | 8 | **27** | **ADVANCE** |
| 2 | Blind-2 | 7 | 6 | 3 | 6 | **22** | DEFER |
| 3 | Blind-6 | 5 | 5 | 3 | 6 | **19** | DEFER |
| 4 | Blind-1 | 3 | 7 | 2 | 6 | **18** | KILL |
| 5 | Blind-5 | 3 | 7 | 2 | 5 | **17** | KILL |
| 6 | Blind-7 | 4 | 4 | 2 | 4 | **14** | KILL |
| 7 | Blind-4 | 1 | 5 | 1 | 5 | **12** | KILL |

Scores represent prospective research judgments. None of the proposed experimental gains count as established evidence.

---

## 2. Individual hostile reviews

### Blind-1 — Semantic Memory Poisoning

**Verdict: KILL · 18/40**

**Simplest explanation.** A tracking system that recursively consumes its own predictions accumulates errors. Correcting a mistaken memory write prevents future error propagation. This is established tracking behavior.

The proposed intervention is scientifically cleaner than the proposed contribution.

**Literature preemption.** The disclosed SENTRY (`2606.24449v2`) overlaps directly with the mechanism, including a memory-write diagnostic and neighbor-aware gating. LiAM-SAM (`2609.28078`) and SAM2Dual (`2608.18640`) further crowd the memory-drift problem. The dossier establishes no specific mechanism that escapes this overlap.

Adding a communication budget does little unless sender information produces measurable value beyond receiver-local memory management.

**Mathematical and algorithmic audit**

- Let \(E_A,E_B\) denote cumulative future identity-error frames. A fivefold improvement requires \(E_A/E_B\leq0.2\), equivalent to an **80% relative reduction**. The proposed 10% survival threshold permits \(E_A/E_B=0.9\). The headline and falsifier are materially disconnected.
- A raw binary \(H\times W\) mask costs \(HW\) bits. A single foreground/background click costs approximately \(\lceil\log_2(HW)\rceil+1\) bits before framing. At illustrative 1080p resolution, these are 259,200 bytes versus 22 bits. No equal-rate comparison is specified.
- Fifty sequences, two branches and 100 future frames require at least **10,000 tracking-frame evaluations**, or 13.89 evaluations/s within 12 minutes, excluding initialization and baselines.
- The effective sample size is approximately 50 sequences, not 5,000 future frames.
- Changing the memory-encoder mask alone requires controlling object pointers, conditioning-frame treatment, object-presence scores, memory selection and all cached features. Otherwise the treatment is bundled.
- Framewise mask IoU is insufficient to establish identity switches. The evaluator needs persistent object IDs and explicit occlusion, disappearance and reappearance handling.

Most importantly, the experiment supplies both arms with the same correction. It identifies the value of writing that correction into memory. It does not establish the incremental value of communicating it.

**Deadliest killer baseline:** **Receiver-only SENTRY-style neighbor-aware memory-write gating, zero additional sender bits.**

**Death prediction:** The causal contrast will probably be observable. The incremental communication benefit will collapse after receiver-local gating and equal-rate sparse correction scheduling.

---

### Blind-2 — Symmetry Capture

**Verdict: DEFER · 22/40**

**Simplest explanation.** Diffusion reconstruction is path-dependent. Earlier measurement injection affects more downstream denoising operations. A spatially correlated facial prior can therefore propagate early reference information further.

That explanation requires neither a special symmetry-capture mechanism nor a novel communication pathology.

**Literature preemption.** DDNM (`2212.00490`) establishes the underlying projection framework. The disclosed Plug-in Posteriors (`2612.39430v1`) creates an unresolved proximity risk concerning posterior conditioning and evidence incorporation. The supplied description does not establish that it studied directional facial asymmetry transfer.

There is a potentially interesting mechanism left here, conditional on a substantially better estimand.

**Mathematical and algorithmic audit**

For a linear measurement operator \(A\), a final data-consistent reconstruction has the form

\[
\hat x=A^\dagger y+(I-A^\dagger A)z.
\]

Consequently,

\[
A(\hat x_E-\hat x_L)=0.
\]

Identical final measurements permit arbitrary differences inside the measurement null space. Output divergence alone establishes very little.

For binary eye states, conditional on asymmetry,

\[
\mathbf1[\hat Y_T=Y_R]=\mathbf1[\hat Y_T\ne Y_T].
\]

Thus the proposed \(S\) is exactly the early-minus-late target-eye error rate on asymmetric examples. It does not distinguish copying the other eye from generic reconstruction degradation.

A stronger experiment holds target state and target measurements fixed, independently switches reference state, and estimates

\[
D=
\big[P(\hat Y_T=1\mid R=1,E)-P(\hat Y_T=1\mid R=0,E)\big]
-
\big[P(\hat Y_T=1\mid R=1,L)-P(\hat Y_T=1\mid R=0,L)\big].
\]

Subtract the corresponding matched-control interaction. Require consistent transfer in both eye directions and both target states.

Additional defects:

- Equal projection count and nominal strength do not equalize influence across diffusion noise levels.
- \(8\times4\times2\times20=1,280\) denoiser evaluations covers the eye schedules. Separate cheek-control schedules raise this to **2,560** before replication.
- Eight identities remain eight independent identity clusters regardless of seed count.
- A learned eye-state evaluator can itself favor symmetry. Blinded human labels or an independently validated crop-only classifier are essential.
- Two binary eye states require only two raw bits jointly. A known target eye requires one bit to specify its state. Actual packet overhead and protection remain unspecified.

**Deadliest killer baseline:** **Transmit the two eye-state bits and enforce the corresponding local reconstruction constraint.**

**Death prediction:** A positive \(S\) may survive. The more demanding reference-state interaction may disappear after controlling for denoising-time influence and evaluator bias.

**Reason for deferral:** The directional transfer hypothesis could support a distinct generative-receiver study. The current estimator cannot identify it.

---

### Blind-3 — Phantom Continuation

**Verdict: ADVANCE · 27/40**

**Simplest explanation.** Repeated-latent PLC keeps feeding obsolete acoustic evidence into a causal decoder. Its recurrent state and convolutional receptive field naturally retain that evidence after recovery.

The meaningful question is whether the LSTM contributes substantial, directionally obsolete contamination beyond ordinary convolutional persistence, and whether trivial decoder policies remove it.

**Literature preemption.** The dossier discloses `2612.08104` and `2612.40493`, without sufficient technical summaries to establish their exact overlap. The first identifier also conflicts with its stated November date under ordinary arXiv identifier conventions. The absence of a verified exact predecessor is encouraging but weak evidence of novelty.

**Mathematical and algorithmic audit**

Assuming the standard 75-Hz latent cadence for the proposed 24-kHz configuration, which must be confirmed during instrumentation:

| Quantity | Exact value |
|---|---:|
| Latent-frame duration | 13.333 ms |
| Samples per latent frame | 320 |
| Nominal bits per latent frame at 3 kbps | 40 |
| Five-frame gap | 66.667 ms / 200 bits |
| Eight-frame gap | 106.667 ms / 320 bits |
| Nine-frame gap | 120 ms / 360 bits |
| Post-recovery measurement window | 4,800 samples / 15 latent frames |

A 60-ms erasure is 4.5 latent frames. The experiment must use integer-aligned gaps or explicitly define packetization and partial-frame treatment.

The decisive intervention must exchange **both \(h\) and \(c\) for both LSTM layers**. Hidden-state-only replacement leaves substantive recurrent memory untouched.

Introduce four branches:

| Arm | Recurrent state at first recovered frame |
|---|---|
| A | Updated through repeated-latent concealment |
| B | Frozen at pre-erasure value |
| C | All zeros |
| D | State from an uninterrupted clean-token donor, used solely for diagnosis |

Every branch inherits identical concealed convolutional caches at recovery. D receives no clean convolutional cache or future-token advantage.

D is important because B is itself obsolete, while C destroys legitimate contextual information. Neither provides an adequate reference for identifying the recoverable recurrent contribution.

Use the no-loss codec reconstruction as the primary acoustic reference. Comparing only against the original waveform would mix codec distortion, latency and erasure recovery.

**Deadliest killer baseline:** **Zero both LSTM hidden and cell states at the first valid latent frame. Additional transmission cost is exactly zero bits.**

**Death prediction:** The likely failure is that convolutional persistence explains most of the tail, or a reset or short replay removes the recurrent contribution without material artifacts. This is cheap enough to test decisively.

The six mandatory gates appear in Section 3.

---

### Blind-4 — Counterfactual Confidence

**Verdict: KILL · 12/40**

**Simplest explanation.** The proposal computes an existing probability-coherence residual and correlates it with prediction error.

**Literature preemption is severe.** The supplied disclosure of `2610.31833v1` already covers LTP incoherence, nuisance variation, inaccurate-answer detection and the limitations of decomposition. `2412.18544` adds related consistency-check precedent.

Moving from textual questions to erased visual ordering information changes the experimental setting. The statistical mechanism remains substantially preempted.

**Mathematical audit**

Write

\[
m=\frac{p_++p_-}{2},\qquad C=|p_0-m|.
\]

If the true conditional probabilities obey the stated equal-weight LTP identity, the supplied inequality follows immediately from the triangle inequality.

Two counterexamples destroy any general error-detection guarantee.

| \(q_0=q_+=q_-\) | \(p_0\) | \(p_+\) | \(p_-\) | \(C\) | Interpretation |
|---:|---:|---:|---:|---:|---|
| 1 | 0 | 0 | 0 | 0 | Completely wrong, perfectly coherent |
| 1 | 1 | 0 | 0 | 1 | Completely correct original, maximal incoherence |

Moreover, equiprobability before observation does not establish

\[
P(b=1\mid\text{received tiles, question})=\tfrac12.
\]

The board-generation and question-selection process must guarantee that conditional equality. Otherwise even the proposed reference identity may be misspecified.

For exact binary completion answers:

- Bit-invariant questions have posterior 0 or 1.
- Bit-sensitive questions have posterior \(1/2\).
- Under the stated balanced design, the optimal expected forced-choice accuracy is therefore **75%**, assuming perfect completion reasoning and conditional equiprobability.

The score also has an obvious comparator already available from the same model calls. If the two completion estimates are reliable, use \(m\) directly for prediction and \(\min(m,1-m)\) for estimated error risk.

Additional problems:

- Three experimental passes plus two nuisance passes yield \(64\times5=320\) evaluations. This accounting is correct.
- Even with an optimistic 32 error and 32 correct cases, the null AUROC standard error is approximately **0.073**. A 0.03 incremental threshold has weak evidentiary value without paired uncertainty analysis.
- One additional raw ordering bit can resolve the entire ambiguity if independently protected. Its reliability depends on framing and joint erasure.

**Deadliest killer baseline:** **Direct completion averaging \((p_++p_-)/2\), with zero additional calls or communication after completion evaluation.**

**Death prediction:** Existing LTP work absorbs the novelty claim, while direct marginalization absorbs the application claim.

---

### Blind-5 — Channel-Dependent Semantic Partitioning

**Verdict: KILL · 17/40**

**Simplest explanation.** Classical multiple-description coding optimizes a weighted combination of side-description and central-description utilities. Changing the joint erasure law changes those weights even when marginal reception remains fixed.

A preferred partition flip is an ordinary crossing of affine expected-utility functions.

**Exact channel audit**

With stationary erasure probability \(p=0.3\) and \(a=P(E\mid E)\),

\[
P(E\mid G)=\frac{p(1-a)}{1-p}.
\]

For \(a=0.8\), the exact value is \(3/35\), approximately 0.085714286.

| Outcome | Independent | Persistent |
|---|---:|---:|
| Both erased | 0.09 | 0.24 |
| First only erased | 0.21 | 0.06 |
| Second only erased | 0.21 | 0.06 |
| Both received | 0.49 | 0.64 |
| Expected descriptions received | 1.40 | 1.40 |

The rounded transition probability 0.0857 yields stationary erasure probability approximately 0.299965. Use the exact fraction for an exact witness.

For a fixed code, let \(u_\varnothing,u_1,u_2,u_{12}\) denote Bayes-optimal conditional utilities and \(x=P(EE)\). Then

\[
U(x)=xu_\varnothing+(0.3-x)(u_1+u_2)+(0.4+x)u_{12}.
\]

Its slope is

\[
U'(x)=u_\varnothing-u_1-u_2+u_{12}.
\]

Therefore the optimal encoder is selected from an upper envelope of straight lines. The disclosed result is entirely compatible with standard MDC optimization.

**Utility audit**

| Comparison | Computed advantage |
|---|---:|
| Aligned versus static | 0.875 pp |
| Aligned versus shuffled | 0.9375 pp |
| Static versus shuffled | 0.0625 pp |

Under equally likely profiles, two selected policies and independent balanced shuffling, the implied always-misaligned utility is

\[
2(0.644125)-0.6535=0.63475.
\]

With symmetric profile-choice error probability \(e\),

\[
U(e)=0.6535-0.01875e.
\]

Thus the adaptive margin over static falls below 0.5 pp when \(e>0.20\), and disappears at \(e=7/15\).

The dossier omits the eight-state probabilities, utility matrix and encoding tables. Consequently the claimed global optimum cannot be independently reproduced from the supplied material.

**Wire-budget audit**

\[
2(256+48)+64=672\text{ B}=5,376\text{ bits}.
\]

- The arithmetic is correct.
- Feedback consumes **9.52%** of the total wire allocation.
- Two one-bit descriptions occupy two forward payloads totaling 4,096 available bits. The toy witness uses approximately **0.049%** of their payload capacity.
- The eight-state source itself requires only three bits for a fixed-length representation.
- If the payloads contain unrelated data or aggregate many source decisions, the missing packing and amortization contract is decisive.
- Charging an unnecessary reverse packet to every static policy artificially suppresses its resource advantage unless that packet is independently mandatory.

**Scaling audit**

For \(n\) source states and \(b\) bits per description, the number of labeled deterministic two-description encoders is \(2^{2bn}\).

| States | Bits/description | Encoder count |
|---:|---:|---:|
| 8 | 1 | 65,536 |
| 16 | 2 | \(2^{64}\) |
| 64 | 3 | \(2^{384}\) |
| 256 | 4 | \(2^{2048}\) |

Alternating optimization provides no global-optimality certificate at the larger sizes. An underoptimized universal encoder can manufacture the entire reported gain.

The deadline-feasible interleaving threat is also quantitative. For the persistent chain,

\[
P(E_t,E_{t+d})=0.09+0.21(5/7)^d.
\]

At separation \(d=10\), joint loss falls to approximately 0.09726, already close to the independent value of 0.09.

**Literature preemption.** Goyal's MDC framework and the disclosed functional source-coding literature already encompass the central optimization structure. No learned phenomenon is required for the witness.

**Deadliest killer baseline:** **Jointly optimized universal MDC with maximum deadline-feasible interleaving and the full reusable wire budget.**

**Death prediction:** The one-bit witness will remain mathematically interesting as a teaching example. Its communication advantage will probably disappear under realistic packing, stronger universal optimization or packet separation.

---

### Blind-6 — False Conversational Closure

**Verdict: DEFER · 19/40**

**Simplest explanation.** Turn-taking models use prosody. Altering phrase-final pitch changes their predictions. This is entirely plausible without a generative-PLC-specific failure mechanism.

**Literature preemption.** VAP already supplies a model explicitly designed around conversational dynamics. The disclosed `2606.23232` and SPEARBench (`2607.05365`) require closer differentiation than their supplied descriptions permit. No novelty credit is awarded for merely demonstrating prosodic sensitivity.

**Causal audit**

The proposal needs three separate links:

1. Packet erasure causes generative PLC to invent a falling contour more frequently than competing PLC methods.
2. That invented contour causally increases false turn-end predictions.
3. Those predictions produce additional erroneous interruption decisions under a causal playout policy.

The resynthesis intervention principally tests link 2. Even a large positive result leaves links 1 and 3 unresolved.

Pitch manipulation can also alter harmonic structure, perceived identity, pitch continuity and resynthesis artifacts. Identical energy and duration do not establish an F0-only treatment. Both arms require the same resynthesis pipeline, including a sham-resynthesized control.

**Statistical and bit-budget audit**

- With 100 mid-turn pauses, a 2 pp FPR change represents **two net examples**.
- If exactly two discordant pairs favor the hypothesis, the exact one-sided paired sign-test probability is 0.25.
- The independent units are the 53 speaker pairs. Multiple events from one pair cannot be counted as independent.
- A 20% relative excess means 2 pp only at a baseline FPR of 10%. At a 5% baseline it means 1 pp.
- Thresholds for matched recall require separate development calibration. Reoptimizing on the evaluation events contaminates the comparison.
- A four-bit posterior has 16 levels, with uniform quantization resolution \(1/15\). At 3 kbps, four raw bits equal 1.33 ms of nominal payload.
- Such a posterior requires causal availability, turn-boundary synchronization and protection against the same burst. Four raw bits are not automatically four reliable wire bits.

**Deadliest killer baseline:** **Conventional PLC supplemented by a protected, causally computed four-bit sender turn posterior.**

**Death prediction:** F0 sensitivity will probably be measurable. The incidence of naturally generated, harmful false closures may be too low to survive speaker-cluster analysis and the side-information baseline.

**Reason for deferral:** A demonstrated natural PLC-to-interruption causal chain could be valuable. The present falsifier tests an intermediate sensitivity rather than that chain.

---

### Blind-7 — Executable Counterexamples

**Verdict: KILL · 14/40**

**Simplest explanation.** This is oracle-guided synthesis, teaching by examples, or candidate elimination over a constrained link. Correct-candidate absence does not establish a genuinely new synthesis mechanism.

**Literature preemption.** Jha et al. already supply the broad oracle-guided synthesis precedent. HumanEval+ (`2305.01210`) is an evaluation resource. Neither the model size nor multicast framing establishes a distinct scientific contribution.

**Bit-budget audit**

Three 32-byte packets provide 768 gross bits.

| Scheme | Maximum source bytes before metadata | Erasures tolerated |
|---|---:|---:|
| Uncoded striping | 96 | 0 |
| Two data packets plus parity | 64 | 1 |
| Threefold repetition | 32 | 2 |

For independent packet erasure probability \(p\), respective complete-message success probabilities are

\[
(1-p)^3,\qquad (1-p)^2(1+2p),\qquad 1-p^3.
\]

At illustrative \(p=0.30\):

| Scheme | Success probability |
|---|---:|
| Uncoded | 34.3% |
| Two-of-three | 78.4% |
| Repetition | 97.3% |

A 96-byte source implementation plus packet-level FEC cannot simultaneously fit inside the stated 96-byte gross budget. The same accounting must apply to examples, fingerprints, patches and source transmission.

The dossier lacks an erasure law, packet metadata, type serialization, input/output delimiters, exception representation and task-identification contract.

**Algorithmic and evaluator defects**

- Four shared candidate implementations require just two selection bits if the correct implementation is present.
- If it is absent, a compact edit to a shared incorrect implementation may be cheaper than the discriminating examples.
- A sender cannot efficiently select receiver-specific counterexamples against an unknown heterogeneous candidate pool without knowledge of that pool or a charged coordination mechanism.
- Replacing a wrong implementation with a correct implementation changes pool quality, diversity and generation context. The proposed presence intervention does not inherently isolate synthesis.
- Mutated benchmarks require independently regenerated target tests and validated mutation semantics.
- Twelve tasks imply 8.33 pp per task. Two additional successes equal 16.67 pp. With two favorable discordances and none against, the one-sided exact sign-test probability remains 0.25.
- Fixed evaluation on twelve hand-selected tasks gives no reliable estimate of performance across source compressibility or receiver heterogeneity.

**Deadliest killer baseline:** **Transmit a minified executable source or compressed patch using a two-of-three erasure code whenever it fits the 64-byte protected payload.**

**Death prediction:** Direct code delivery wins on short tasks. On longer tasks, example-selection and synthesis failures dominate. The remaining favorable subset risks being defined retrospectively by baseline failure.

---

# 3. Authorized Stage-1 falsifier

## Blind-3 only — maximum 15 A800 GPU-minutes

**Disposition:** Authorize the diagnostic experiment only. No training, hyperparameter search, confirmation evaluation or automatic escalation.

**Data restriction:** Use exclusively unlocked development material. **`0/18` locked confirmation holdouts may be accessed**, including for debugging, threshold selection, timing, visualization or negative controls.

### Fixed experimental contract

- One frozen EnCodec-24kHz decoder at 3.0 kbps.
- 64 independently constructed synthetic transitions comprising 48 voiced-to-voiced pitch changes, balanced by direction, and 16 voicing transitions.
- 32 development speech boundaries from distinct speakers where available, with independently established transition annotations.
- Five-frame and nine-frame erasures, paired across branches.
- Identical future tokens, cached convolutional activity, decoding alignment and concealed histories.
- Branches A–D as defined above.
- Additional zero-bit controls consisting of two- and four-frame valid-history replay, plus a conventional fill/crossfade control.
- No-loss codec reconstruction as the reference.

For voiced transitions, use fixed 20-ms analysis windows at 10-ms stride over the recovered 200 ms. Require independently validated pitch detection. Define old-event persistence \(T_j\) as accumulated old-pitch classifications, accounting for clean-reference classifications. Score unvoiced or invalid recovery separately so muting cannot masquerade as correction.

Define normalized post-recovery waveform error

\[
L_j=
\frac{\sum_{t=t_r}^{t_r+199.99\mathrm{ms}}
(\hat x_j(t)-x_{\rm clean}(t))^2}
{\sum_{t=t_r}^{t_r+199.99\mathrm{ms}}x_{\rm clean}(t)^2+\epsilon}.
\]

Aggregate repeated gap lengths within each independent source before directional testing.

### Strict sequential gates

Every gate is mandatory. A failed gate terminates the experiment immediately. No compensating score, retrospective subgroup selection or threshold adjustment.

| Gate | Maximum incremental GPU-min | Mandatory pass condition | Immediate kill condition |
|---|---:|---|---|
| **S1 — Instrumentation** | 1.5 | Streaming no-loss reconstruction agrees with reference within normalized RMS error \(10^{-4}\). All recovery branches have identical pre-recovery waveform and convolutional caches. Both LSTM layers expose \(h,c\). | Any failed invariant, inaccessible state, or incompatible streaming implementation. |
| **S2 — Evaluator validity** | 1.5 | At least 90% correct clean pitch-state classifications in each direction, at least 90% correct clean voicing classifications, and median sham excess persistence ≤5 ms. | Any threshold missed, including unreliable pitch tracking. |
| **S3 — Material phenomenon** | 2.0 | Arm A has median excess old-event persistence ≥20 ms across voiced transitions, with ≥24/48 independent transitions reaching 20 ms and median ≥10 ms in each direction. | Effect is small, direction-specific or concentrated in a few examples. |
| **S4 — Recurrent attribution** | 2.5 | Clean-state donor D reduces median persistence by ≥10 ms versus A, improves ≥31/48 independent voiced transitions, and reduces aggregate normalized error by ≥15%. A versus B must also exhibit a median absolute paired persistence change ≥10 ms with a consistent direction in ≥31/48 transitions. | Donor exchange fails, freeze/update contrast is negligible, or conv-only persistence explains the observed tail. |
| **S5 — Trivial-fix survival** | 3.5 | The strongest fixed zero-bit reset, freeze, replay or fill policy leaves ≥10 ms median excess persistence and retains at least 25% of the A-to-D recoverable persistence gap. | Any cheap fixed policy removes ≥75% of the recoverable gap without material artifact, or leaves <10 ms excess without material artifact. |
| **S6 — Real-speech transfer** | 3.0 | On 32 independent development speech boundaries, D reduces aggregate normalized recovery error ≥15% versus A and ≥10% versus the strongest S5 fixed policy. D beats that policy on ≥22/32 speakers. Independently labeled old-event continuation also decreases on the eligible voiced subset. | Any threshold missed, inadequate independent annotations, or the synthetic result fails to transfer. |
| **Total** | **14.0** | **All six gates passed in sequence.** | **Hard stop at 15.0 GPU-min including overhead.** |

For S5, define a material artifact prospectively as either more than 5% additional aggregate recovery error relative to A or more than 2 pp additional invalid/incorrect voicing classifications. A cheap policy showing excessive artifacts does not qualify as a successful fix. Apply the persistence criteria to artifact-eligible policies, with the unmodified A branch available as the fallback.

For the directional gates, 31/48 and 22/32 correspond respectively to one-sided fair-sign tail probabilities of approximately 0.0297 and 0.0251 under independent, untied observations. These are screening thresholds, not confirmatory significance claims.

**The clean-state donor is an oracle diagnostic.** Passing S6 establishes a potentially valuable recurrent-state mechanism. It does not establish a deployable concealment algorithm. A subsequent stage would still need a causal, sender-feasible or receiver-feasible approximation to that donor state.

---

## 4. Final panel disposition

| Candidate | Predicted decisive failure | Decision |
|---|---|---|
| Blind-1 | SENTRY memory gating absorbs incremental value | **KILL** |
| Blind-2 | Asymmetric classification error masquerades as reference copying | **DEFER** |
| Blind-3 | Zero-reset or short replay eliminates contamination | **ADVANCE** |
| Blind-4 | Direct marginalization and disclosed LTP preemption | **KILL** |
| Blind-5 | Classical MDC utility crossing and unrealistic payload utilization | **KILL** |
| Blind-6 | Artificial pitch intervention fails to establish naturally occurring PLC harm | **DEFER** |
| Blind-7 | Protected executable source or patch dominates witness transmission | **KILL** |

**Maximum recommended immediate expenditure: 15.0 of 314.3 available GPU-minutes.**

**Remaining rolling budget after maximum expenditure: 299.3 GPU-minutes.**

**Locked confirmation holdouts: `0/18` accessed, `0/18` authorized.**

There is no defensible second advance in this round.