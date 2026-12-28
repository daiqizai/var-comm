# R23-REV — Blind Hostile Adversarial Review

**Cycle 6 · Round 23 · Overturning Common Intuitions & Finding Counterexamples**

## 1. Executive decision

**Authorize exactly ONE Stage-1 pilot — `Blind-4`. Leave the second slot vacant.**

`Blind-4` contains a genuine counterexample to marginal-reliability routing, an exact analytical boundary, and a potentially valuable impossibility result. Its principal weakness is that the proposed neural phenomenon may reduce entirely to classical conditional scheduling. The pilot must confront that possibility directly.

`Blind-1` and `Blind-7` merit reconsideration after resolving substantial experimental confounds. `Blind-2`, `Blind-3`, `Blind-5`, and `Blind-6` have more fundamental weaknesses.

| Rank | Candidate | Depth /10 | Novelty /10 | Causality /10 | PhD potential /10 | Total /40 | Verdict |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | Blind-4 — Weaker expert | 9 | 7 | 9 | 8 | **33** | **ADVANCE** |
| 2 | Blind-1 — Compression grid | 9 | 8 | 7 | 7 | **31** | DEFER |
| 3 | Blind-7 — Anti-interleaving | 8 | 7 | 6 | 7 | **28** | DEFER |
| 4 | Blind-6 — Poisonous keyframe | 7 | 5 | 6 | 5 | **23** | KILL |
| 5 | Blind-2 — Continuation curse | 6 | 5 | 6 | 5 | **22** | KILL |
| 6 | Blind-5 — Anti-AoI | 5 | 3 | 6 | 4 | **18** | KILL |
| 7 | Blind-3 — Consensus inversion | 4 | 2 | 5 | 3 | **14** | KILL |

### Resource authorization

| Resource | Authorized |
|---|---:|
| Stage-1 pilots | **1** |
| Aggregate CPU budget | **15.0 CPU-min** |
| Aggregate A800 budget | **0.0 GPU-min** |
| Locked confirmation holdouts opened | **0** |

The analytical witnesses were independently recomputed. Public documentation and relevant prior work were checked. No pilot was executed, no Git command was run, and no locked confirmation holdout was opened.

The cleanroom does not expose the claimed local model caches or a usable GPU through its default environment. Consequently, dossier statements about local availability remain unverified here. Public accessibility and actual pilot readiness are separate judgments.

---

# 2. Individual adversarial audits

## Blind-1 — The Stationary Artifact Trap

**Score: 31/40 · DEFER**

### ① Simpler explanation and confounders

This is the strongest unapproved candidate. The balanced reconstruction design is genuinely clever. For any additive single-frame metric, the two policies have identical aggregate values.

However, the important confounder survives this balancing completely.

**JPEG and RAFT share an eight-pixel spatial period.** Torchvision's RAFT implementation explicitly requires eightfold spatial downsampling in its feature and context encoders. [Torchvision RAFT source](https://github.com/pytorch/vision/blob/main/torchvision/models/optical_flow/raft.py)

An apparent JPEG-phase crossover could therefore arise from:

- Encoder stride and translation-equivariance failures.
- Phase-dependent correspondence sampling.
- Compression-residual correlations between frames.
- Different motion magnitudes, depths, occlusions and textures in \(S_0\) versus \(S_4\).
- Padding effects extending beyond the nominal excluded border.

Identical frame marginals do not establish identical correspondence difficulty.

There is also a conceptual overreach. Two independent JPEG images do not establish a general phenomenon in motion-compensated video compression.

### ② Deadliest baseline

**A fixed, zero-bit decoder-side deblocking filter applied to both policies.**

If ordinary deblocking eliminates the crossover, the contribution becomes a narrow artifact-suppression observation.

### ③ Decisive kill experiment

Use 32 predetermined real KITTI training pairs with valid non-occluded flow. Define

\[
S_r=\{p:\operatorname{dist}_8(u_{\rm GT}(p),r)\leq1\},
\]

and

\[
G_r=\frac{\operatorname{EPE}_{\rm consistent}
-\operatorname{EPE}_{\rm inconsistent}}
{\operatorname{EPE}_{\rm consistent}}.
\]

Run the following factorial controls at JPEG Q8 and Q15:

1. Original balanced AA/BB versus AB/BA comparison.
2. Repeat after fixed decoder-side deblocking.
3. Translate both reconstructed inputs together by 0, 2, 4 and 6 pixels relative to the network's sampling lattice, then undo the translation in the predictions.
4. Include identically padded, lossless controls.
5. Change relative JPEG-grid displacement from four pixels to two pixels and test whether the favorable motion phase moves accordingly.

Keep labels, evaluation regions and valid support identical across arms. Aggregate by independent scene or image pair.

**H1 survives** if the preferred motion phase tracks the relative JPEG-grid displacement, survives common input translations and deblocking, and produces \(G_4\geq5\%\) with \(G_0<0\).

**H2 wins** if the effect follows the network's absolute sampling lattice, appears in the lossless controls, or vanishes after deblocking.

The valuable negative result would establish a measurable interaction between compression phase and correspondence-network sampling.

### ④ Score

| Depth | Novelty | Causality | PhD potential |
|---:|---:|---:|---:|
| 9 | 8 | 7 | 7 |

### ⑤ Verdict — `DEFER`

The necessary falsifier is larger than the dossier acknowledges. The official [KITTI flow download](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=flow) is 2 GB, and local availability of the required 32 labeled pairs is unverified.

Reconsider after confirming accessible development pairs and fitting the deblocking and lattice controls inside the budget.

---

## Blind-2 — The Continuation Curse

**Score: 22/40 · KILL**

### ① Simpler explanation and preemption

The proposed counterexample is ordinary Bayesian prior domination.

For acoustic observation \(x\) and history \(h\),

\[
\log\frac{P(7\mid x,h)}{P(9\mid x,h)}
=
\log\frac{P(x\mid7,h)}{P(x\mid9,h)}
+
\log\frac{P(7\mid h)}{P(9\mid h)}.
\]

Removing acoustic evidence while supplying an unusually predictive prefix can reverse the preferred answer without any pathological receiver behavior.

The preceding transcript is correct, but its predictive implication is deliberately violated. The experiment conflates historical correctness with future informativeness.

Additional weaknesses:

- A single counting sequence is an exceptionally strong language-model cue.
- Selecting examples where context-free decoding succeeds introduces selection bias.
- FSDD has six speakers in its public release. A four-speaker development subset cannot provide 48 mutually speaker-disjoint observations. [FSDD dataset](https://github.com/Jakobovski/free-spoken-digit-dataset)
- The stated headline threshold of 25 percentage points equals 12/48 net additional errors. The proposed 8/48 gate is only 16.7 percentage points.
- Whisper prompt sensitivity and hallucinations already have substantial prior coverage. [Prompt understanding study](https://arxiv.org/abs/2406.05806) · [Careless Whisper](https://arxiv.org/abs/2402.08021)

### ② Deadliest baseline

**Zero-bit context reset evaluated over an honest mixture of expected and unexpected continuations.**

A result restricted to deliberately surprising utterances cannot establish that resetting context improves expected recognition quality.

### ③ Decisive kill experiment

Use 48 independently selected speakers from an unlocked speech-command development pool. For each speaker, include both a genuine continuation and a deviation.

Cross:

- Ordered history, token-matched permuted history and reset.
- Intact audio, 20% erasure and 35% erasure.
- At least four independently predetermined continuation patterns.

Measure the degradation-specific interaction

\[
D=(e_{O,\rm damaged}-e_{P,\rm damaged})
 -(e_{O,\rm intact}-e_{P,\rm intact}).
\]

Estimate the continuation prevalence at which contextual decoding becomes beneficial:

\[
\pi^*=\frac{C}{B+C},
\]

where \(B\) is the benefit on genuine continuations and \(C\) is the penalty on deviations.

**Kill** if the effect is confined to counting, explained by ordinary prior weighting, or dominated by reset or posterior averaging across the relevant mixture.

The potentially useful law is the acoustic-quality-dependent contextual reliability threshold \(\pi^*\). The proposed counting anomaly alone cannot establish it.

### ④ Score

| Depth | Novelty | Causality | PhD potential |
|---:|---:|---:|---:|
| 6 | 5 | 6 | 5 |

### ⑤ Verdict — `KILL`

The advertised anomaly is easily manufactured using a strong linguistic prior. A substantially redesigned study of contextual reliability could be worthwhile.

---

## Blind-3 — The Consensus Inversion

**Score: 14/40 · KILL**

### ① Simpler explanation and preemption

The central result is essentially built into the proposed calculation.

For independent binary samples,

\[
M_9(p)=\sum_{k=5}^{9}\binom9k p^k(1-p)^{9-k}.
\]

Then

\[
M_9(p)<p \quad\text{for }0<p<0.5,
\]

and the inequality reverses above \(0.5\).

For example:

| Single-sample accuracy | Nine-vote accuracy | Change |
|---:|---:|---:|
| 0.30 | 0.0988 | −20.12 pp |
| 0.40 | 0.2666 | −13.34 pp |
| 0.60 | 0.7334 | +13.34 pp |
| 0.70 | 0.9012 | +20.12 pp |

The video domain supplies the distribution of \(p_i\). The voting inversion follows algebraically.

There is another damaging observation. For a perfectly direction-insensitive receiver evaluated on balanced forward/reverse pairs, paired correctness probabilities are \(p\) and \(1-p\). Since

\[
M_9(p)+M_9(1-p)=1,
\]

the aggregate voting gain is exactly zero.

**High reversal inconsistency alone cannot explain negative aggregate voting gain.**

The dossier's [majority-vote paper](https://arxiv.org/abs/2612.11523) is real, although its heterogeneous judge-panel setting differs from repeated sampling of a single VLM. Temporal reversal weakness has also been directly studied in [Time-Reversal On-Policy Distillation for Video LLMs](https://arxiv.org/abs/2612.01875).

### ② Deadliest baseline

**Zero-bit reverse-consistency posterior fusion**, with reverse predictions mapped back to the forward label space:

\[
q_{\rm fused}(y\mid V)=
\frac{q(y\mid V)+q(\operatorname{opp}(y)\mid\operatorname{rev}V)}{2}.
\]

Compare at equal inference cost.

### ③ Decisive kill experiment

Use 64 genuine reversible-action clips, each with its reversed counterpart, counterbalanced answer-token assignments, intact and degraded versions, and a frozen VLM exposing binary logits.

Measure:

1. Directional accuracy and exact voting gain.
2. The forward/reverse asymmetry remaining after label counterbalancing.
3. Accuracy after reverse-consistency fusion.
4. Whether degradation introduces a systematic directional asymmetry beyond canonical answer preference.

**Kill** if the observed inversion is fully predicted by the measured \(p_i\) distribution without an independently demonstrated temporal mechanism.

A meaningful finding would identify a degradation-induced symmetry-breaking law. Majority amplification itself contributes little scientific novelty.

### ④ Score

| Depth | Novelty | Causality | PhD potential |
|---:|---:|---:|---:|
| 4 | 2 | 5 | 3 |

### ⑤ Verdict — `KILL`

No named, verified pilot-ready model and dataset are supplied. More importantly, the central voting result is mathematically predetermined.

---

## Blind-4 — Give the Better Channel to the Weaker Neural Expert

**Score: 33/40 · ADVANCE**

### ① Simpler explanation and analytical audit

The analytical witness is correct.

Let \(H,L,C\) denote binary reception indicators and define

\[
d_0=U(A)-U(B),\qquad
d_1=U(A,C)-U(B,C).
\]

The advantage of assigning \(A\) to \(H\) is exactly

\[
\begin{aligned}
\Delta
&=d_0[P(100)-P(010)]\\
&\quad+d_1[P(101)-P(011)].
\end{aligned}
\]

Define

\[
q=P(101)-P(011).
\]

Since \(P(H)-P(L)=0.10\),

\[
\boxed{\Delta=0.10d_0-(d_0-d_1)q.}
\]

For \(d_0=0.12,\ d_1=0.03\),

\[
\Delta=0.012-0.09q.
\]

The following independently constructed distributions reproduce the dossier's exact witness.

| Reception mask HLC | Regime X | Regime Y |
|---|---:|---:|
| 000 | .025 | .025 |
| 001 | .025 | .025 |
| 010 | .025 | .225 |
| 011 | .225 | .025 |
| 100 | .275 | .075 |
| 101 | .075 | .275 |
| 110 | .175 | .175 |
| 111 | .175 | .175 |
| **Routing advantage** | **+2.55 pp** | **−1.05 pp** |

Both distributions preserve the prescribed marginals, the complete \(H,L\) joint distribution, and the packet-count histogram

\[
(0.025,0.325,0.475,0.175).
\]

### The real threat

This could be entirely classical expected-utility scheduling. An empirical scheduler that estimates the mask probabilities and utilities already possesses the sufficient information for optimal routing.

There is no demonstrated need for a learned routing policy.

The original witness also uses a strong negative pairwise reception dependency in each regime. Such couplings deserve explicit scrutiny before making realistic wireless claims.

### Stronger falsifier — nonnegative pairwise correlations

Impose

\[
\operatorname{Cov}(H,C)\geq0,\qquad
\operatorname{Cov}(L,C)\geq0.
\]

Then

\[
q=P(HC)-P(LC)\leq0.50-0.30=0.20.
\]

Consequently, for \(d_0>d_1>0\),

\[
\Delta<0
\Longrightarrow
\boxed{\frac{d_1}{d_0}<0.5.}
\]

Moreover, obtaining a reversal of at least 0.5 percentage points requires

\[
\boxed{0.10d_0-0.20d_1\geq0.005.}
\]

These are useful necessary conditions under the stated marginals. They turn a potentially disappointing empirical result into a meaningful impossibility boundary.

I independently constructed a stricter pair of full-support regimes:

| Reception mask HLC | \(X_+\) | \(Y_+\) |
|---|---:|---:|
| 000 | .1450 | .1450 |
| 001 | .0050 | .0050 |
| 010 | .0525 | .1475 |
| 011 | .0975 | .0025 |
| 100 | .1525 | .0575 |
| 101 | .0975 | .1925 |
| 110 | .1500 | .1500 |
| 111 | .3000 | .3000 |
| **Routing advantage** | **+1.20 pp** | **−0.51 pp** |

All three pairwise reception correlations are positive. Both regimes preserve the marginal probabilities, \(H,L\) joint law and packet-count histogram.

This stricter witness is mandatory in Stage 1.

### ② Deadliest baseline

**A causal empirical expected-utility scheduler using observed reception-mask frequencies and frozen sensor-subset utilities.**

It must optimize over the same feasible routing actions. Matching its performance is acceptable for a scientific counterexample. Claiming a new neural scheduler would require additional evidence.

### ③ Decisive kill experiment

Measure real subject-disjoint sensor utilities on [UCI PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring), which provides nine subjects and wrist, chest and ankle IMUs. The published archive is 656.3 MB.

Test whether the measured utilities:

1. Preserve \(d_0>d_1>0\) on unseen development subjects.
2. Cross the analytical routing boundary.
3. Retain the reversal under the positive-correlation witness.
4. Produce actionable gains using exclusively past reception masks.
5. Survive equal-budget redundancy and static routing.

**Positive scientific outcome:** complementary information can reverse marginal-reliability routing even with positive pairwise reception correlations.

**Negative scientific outcome:** measured redundancy is insufficient to cross an explicit, provable feasibility boundary, or classical redundancy dominates the routing intervention.

The second outcome is scientifically useful if reported with its precise utility and channel assumptions.

### ④ Score

| Depth | Novelty | Causality | PhD potential |
|---:|---:|---:|---:|
| 9 | 7 | 9 | 8 |

### ⑤ Verdict — `ADVANCE`

Authorize a tightly bounded mechanism pilot. The generality of the result across natural wireless traces remains unestablished.

---

## Blind-5 — Anti-AoI Temporal Selection

**Score: 18/40 · KILL**

### ① Simpler explanation and preemption

All four analytical variance values check out.

| Remote age \(a\) | Local age \(b\) | Variance in \(\sigma^2\) |
|---:|---:|---:|
| 1 | 0 | 41 |
| 1 | 5 | 6.625 |
| 4 | 0 | 5 |
| 4 | 5 | 145 |

Unfortunately, this is ordinary two-point velocity estimation with a poorly conditioned temporal baseline.

The analytical reversal follows directly from the denominator \((a-b)^2\). No neural inference phenomenon is required.

The broader freshness dogma has already been challenged by research explicitly studying nonmonotonic inference error and selection from buffered observations. [How Does Data Freshness Affect Real-time Supervised Learning?](https://webhome.auburn.edu/~yzs0078/AoI_LearningV4.pdf)

A further modeling concern is that MOT17 single-camera detections do not automatically instantiate independent remote and local sensing processes. Their errors may be strongly correlated.

### ② Deadliest baseline

**Timestamp-aware constant-velocity Kalman filtering with frame selection minimizing predicted posterior forecast variance.**

This baseline operationalizes the claimed phenomenon directly.

### ③ Decisive kill experiment

Use real MOT17 development trajectories with fixed detection streams, matched delay swaps and identical detector-call budgets.

Compare newest-first, best static age, maximum temporal separation, covariance-minimizing selection and the proposed learned selector.

Introduce a measurable curvature dimension. Under constant acceleration \(\alpha\), the two-point extrapolator has squared bias

\[
\operatorname{Bias}^2=
\frac{\alpha^2}{4}(h+a)^2(h+b)^2.
\]

For \(a=1,h=4\), the older observation \(b=5\) is advantageous over \(b=0\) only when

\[
\frac{|\alpha|}{\sigma}<0.291
\]

under the stated independent, equal-variance noise model and frame-time units.

Test the predicted crossover against observed trajectory curvature and detector noise.

**Kill** if the classical baseline captures at least 95% of the learned gain or if no residual benefit survives realistic error correlations and compute-matched low-resolution tracking.

This could produce a useful calibration study of motion curvature and observation spacing. The underlying analytical insight is already classical.

### ④ Score

| Depth | Novelty | Causality | PhD potential |
|---:|---:|---:|---:|
| 5 | 3 | 6 | 4 |

### ⑤ Verdict — `KILL`

The core effect follows directly from linear estimation geometry, and the general anti-freshness claim faces prior-art preemption.

---

## Blind-6 — The Poisonous Keyframe

**Score: 23/40 · KILL**

### ① Simpler explanation and implementation failure

The headline overstates the information-theoretic conclusion.

An optimal receiver possessing the extra observation can ignore it. Therefore, for unrestricted receiver policies,

\[
R^*(\text{history},\text{extra observation})
\leq R^*(\text{history}).
\]

The proposed anomaly concerns the behavior of a particular forced association-and-update algorithm.

There are three serious defects.

**Default SORT cannot execute the proposed comparison faithfully.** Its reference implementation uses `max_age=1` and deletes tracks after exceeding that age. A nine-frame outage destroys the pre-crossing tracks unless the lifecycle is changed. [Reference SORT implementation](https://github.com/abewley/sort/blob/master/sort.py)

**Perfect boxes do not provide perfect identity observations.** Unordered ground-truth detections remove localization uncertainty while retaining association uncertainty.

**Ambiguous assignment handling is established prior art.** Explicit association ambiguity modeling was already investigated in [Modelling Ambiguous Assignments for Multi-Person Tracking in Crowds](https://openaccess.thecvf.com/content/WACV2022W/HADCV/papers/Stadler_Modelling_Ambiguous_Assignments_for_Multi-Person_Tracking_in_Crowds_WACVW_2022_paper.pdf).

The cited [HIVE-ECIA v2](https://arxiv.org/abs/2611.19897) was withdrawn on 18 November 2026. It should not be treated as established published evidence.

### ② Deadliest baseline

**Zero-bit separation of instantaneous localization from persistent identity-state updates.**

Display or use the recovered boxes immediately for localization. Update persistent identity states only when association confidence passes a predetermined gate.

This can preserve the localization gain while reproducing the outage arm's identity behavior whenever association is judged unsafe.

### ③ Decisive kill experiment

Use unique MOT17 training sequences from the publicly listed [9.7 MB labels archive](https://motchallenge.net/data/MOT17/), deduplicating detector variants.

Freeze `max_age=15`, preserve pre-burst identities, prohibit replacement-track relabeling, and maintain identical birth/death rules.

Evaluate at least 30 distinct real crossings in five arms:

| Arm | Mid-burst behavior |
|---|---|
| A | No observation |
| B | Exact boxes, ordinary Hungarian update |
| C | Same boxes, oracle identity update |
| D | Same boxes, ambiguity-gated identity update |
| E | Exact localization output, no persistent identity update |

For D, use fixed assignment-gap thresholds of 0, 0.05, 0.10 and 0.20 in mean IoU units, with an additional overlap rejection threshold of 0.4. Choose the gate using development sequences separate from those being scored.

Measure persistent swaps, unrecovered identities, localization error and update coverage.

**H1 requires** excess swaps in B, at least 50% removal by C, and residual harm surviving a useful ambiguity-aware gate.

**Kill** if E retains the localization benefit while matching A's identity outcome, or D removes the excess without material performance loss elsewhere.

The surviving scientific question would concern the calibration of ambiguous update decisions. The original claim that recovering the frame intrinsically destroys identity cannot survive unrestricted receiver choice.

### ④ Score

| Depth | Novelty | Causality | PhD potential |
|---:|---:|---:|---:|
| 7 | 5 | 6 | 5 |

### ⑤ Verdict — `KILL`

Excellent dataset accessibility cannot rescue a counterexample dependent on compulsory unsafe updates and an initially incompatible tracker lifecycle.

---

## Blind-7 — The Anti-Interleaving Effect

**Score: 28/40 · DEFER**

### ① Simpler explanation and confounders

The lexical-coverage hypothesis is interesting. The proposed isolation experiment is insufficient.

Twenty isolated holes touching three words and twenty holes touching ten words must generally differ in several additional properties:

- Inter-hole spacing and concealment recovery time.
- Fraction of each affected word erased.
- Phoneme class and phonetic information content.
- Word duration, frequency and predictability.
- Decoder-state contamination from earlier holes.

Matching boundary count and aggregate energy does not remove these differences.

Furthermore, distributed speech recognition has long studied burst lengths, interleaving and loss compensation. [Milner and James, Eurospeech 2003](https://www.isca-archive.org/eurospeech_2003/milner03_eurospeech.pdf)

A modern ASR reversal under practical concealment could still be novel. Zero-filled waveform deletion alone provides weak evidence.

### ② Deadliest baseline

**Real stateful Opus packet-loss concealment using correctly packetized 20-ms frames.**

The [Opus decoder API](https://opus-codec.org/docs/opus_api-1.5/group__opus__decoder.html) explicitly supports lost packets through null-input decoding. A missing `opusenc` executable alone does not establish that PLC is unavailable.

Ordinary EnCodec reconstruction or waveform cross-fading cannot automatically be classified as genuine packet-loss concealment.

### ③ Decisive kill experiment

Select 64 unlocked, speaker-balanced development utterances containing at least ten aligned words.

For each utterance, construct four masks:

1. One contiguous 400-ms burst.
2. Twenty dispersed 20-ms losses.
3. Twenty isolated holes affecting three or four words.
4. Twenty isolated holes affecting at least ten words.

Match or explicitly stratify voiced energy, phoneme categories, duration, word predictability, spacing distribution and decoder recovery opportunities. Reject utterances lacking feasible matched masks.

Run both frozen ASR models on:

- Clean codec round-trip.
- Zero-fill.
- Stateful Opus PLC.

Define

\[
D_{\rm burst}=\mathrm{WER}_{\rm dispersed}
-\mathrm{WER}_{\rm concentrated},
\]

\[
D_{\rm lexical}=\mathrm{WER}_{\rm many\ words}
-\mathrm{WER}_{\rm few\ words}.
\]

Use speaker-clustered paired uncertainty estimates and report substitutions, deletions and insertions separately.

**H1 survives** if practical PLC retains \(D_{\rm burst}\geq3\) pp and \(D_{\rm lexical}\geq2\) pp across both model families, after matching the remaining acoustic damage variables.

**H2 wins** if PLC reverses the effect or lexical coverage loses explanatory power after conditioning on recovery time and phonetic damage.

A valuable result in either direction would characterize the crossover between lexical damage dispersion and codec recovery capability.

### ④ Score

| Depth | Novelty | Causality | PhD potential |
|---:|---:|---:|---:|
| 8 | 7 | 6 | 7 |

### ⑤ Verdict — `DEFER`

There is a credible research question here. The dossier has not established that alignment, feasible matched masks, both frozen models and genuine PLC are available within 12 A800 GPU-min.

The ASR-only communication claim must also confront sender-side transcript transmission whenever sender inference is allowed.

---

# 3. Mandatory Stage-1 authorization

## `Blind-4` only

**Hard cap — 15.0 CPU-min, equivalent to 900 cumulative CPU-seconds.**

Single-thread execution. No GPU. No automatic extension. Include preprocessing, model fitting, routing simulations and baseline evaluation in the compute accounting.

The following is the mandatory gate text for the authorized pilot.

### `S1 — ACCESS_AND_FREEZE`

> Use only public, unlocked PAMAP2 Protocol data. Record the dataset identity, subject IDs, preprocessing specification, feature dimensions, classifier configuration and random seeds before scoring. Use hand, chest and ankle IMUs only. Exclude heart-rate and invalid orientation channels. Segment non-overlapping five-second windows with a single valid activity label. Exclude transition label 0. Fix discovery subjects 101–104 and development-evaluation subjects 105–109. Require at least three development-evaluation subjects with eight or more represented activities. No reassignment after results are observed. No locked confirmation holdout may be located, opened, inspected, scored or used for selection. KILL_STOP immediately on unavailable data, subject overlap, insufficient eligible subjects, missing dependencies or projected compute-cap violation.

### `S2 — REAL_UTILITY_AND_ORDERING`

> Train one lightweight, fixed-seed, universal mask-conditioned fusion classifier using discovery subjects only. Use identical per-site feature dimensions and equal-size transmitted packets. Include all eight reception masks during training with equal mask weights. Include explicit mask indicators. Use subject-balanced accuracy as the utility. Estimate discovery utilities with leave-one-subject-out predictions. Select the sensor permutation maximizing the smaller predicted signed routing margin across X+ and Y+, subject to d0 > d1 > 0. Resolve ties lexicographically. Freeze this permutation before evaluation on subjects 105–109. Freeze the final classifier after refitting on discovery subjects. Evaluate all eight mask utilities exactly on eligible development-evaluation subjects. KILL_STOP if no discovery ordering qualifies, if the frozen ordering fails d0 > d1 > 0 on evaluation, or if 0.10d0 − 0.20d1 < 0.005.

A suitable bounded implementation is a shared lightweight classifier using fixed time-domain window features and a small hidden layer. No classifier architecture search is authorized.

### `S3 — EXACT_REVERSAL_AND_INVARIANCE`

> Evaluate the frozen ordering analytically against the exact X, Y, X+ and Y+ mask distributions specified in this review. Verify normalization, all individual marginals, the entire H,L joint distribution, packet-count histograms, expected transmitted bytes and the positive pairwise reception correlations required for X+ and Y+. Compute routing advantages by direct enumeration over all eight masks and independently through Δ = 0.10d0 − (d0 − d1)q. Require agreement within 10⁻¹⁰. Require ΔX ≥ 0.005, ΔY ≤ −0.005, ΔX+ ≥ 0.005 and ΔY+ ≤ −0.005. Require the predicted reversal direction to hold on a strict majority of eligible development-evaluation subjects. Report every subject separately. KILL_STOP on any failed invariant, incorrect analytical equality, missing sign crossover, failed margin or failed subject-majority condition.

### `S4 — CAUSAL_HISTORY_AND_LETHAL_CONTROLS`

> Generate 100 independently seeded reception traces, each containing eight alternating 512-epoch blocks of X+ and Y+, with starting regime randomized and hidden from the scheduler. Use seeds 23000–23099. Estimate reception-mask frequencies only from the previous 64 epochs. Use frozen discovery utilities for action selection and development-evaluation utilities solely for scoring. During the first 64 epochs use the discovery-optimal static action. Never supply the current reception mask, future masks, regime identity, evaluation labels or evaluation utilities to the scheduler. Evaluate the marginal-strength rule, both fixed A/B routings, the discovery-optimal static route, the causal empirical expected-utility scheduler, the regime-aware routing oracle, all feasible equal-payload whole-packet duplication assignments, and the equal-budget per-sensor redundancy control specified below. Report gain relative to the best fixed A/B route and relative to the strongest feasible static or redundancy baseline. Require positive oracle gain and causal retention of at least 50% of oracle gain over the best fixed A/B route. KILL_STOP on causal leakage, nonpositive oracle gain, retention below 50%, or elimination of the causal advantage by an equal-budget feasible baseline.

### `S5 — ROBUSTNESS_AND_FINAL_STOP`

> Report the complete frozen utility table, d0, d1, d1/d0, analytical crossover q*, all four routing margins, per-subject results, causal gains, oracle gains, redundancy results, transmitted bytes and cumulative CPU-seconds. Repeat the causal scheduler with fixed history lengths 16 and 128 as sensitivity checks without selecting among them. Report subject-level leave-one-out sensitivity and paired trace-level uncertainty. Require a positive causal advantage over the strongest feasible static or redundancy baseline for the primary 64-epoch scheduler and at least one sensitivity setting. Require the primary advantage to remain positive under every leave-one-evaluation-subject-out aggregation. KILL_STOP if any mandatory result is missing, if the primary result depends on a single evaluation subject, if the cumulative budget reaches 900 CPU-seconds, or if any locked confirmation holdout is accessed. PASS_STAGE1 authorizes only subsequent scientific review. It grants no permission to open confirmation holdouts.

---

## 4. Mandatory lethal-control specification for Blind-4

The following controls are part of the authorized pilot.

| Control | Exact requirement | Failure interpretation |
|---|---|---|
| Marginal-strength routing | Always assign stronger individual expert to H | Original dogma |
| Best static A/B route | Evaluate both fixed permutations | Dynamic routing may be unnecessary |
| Empirical scheduler | Maximize estimated utility using strictly past masks | Classical method may explain the entire effect |
| Whole-packet duplication | Enumerate all nine H/L assignments from A, B, C with C fixed | Duplication may dominate complementary routing |
| Unrestricted static sensitivity | Enumerate all 27 three-link source assignments when physically feasible | Fixed-C restriction may manufacture the result |
| Per-sensor redundancy | Split each packet into two equal symbols, permit independently generated same-sensor redundancy, and reconstruct a sensor feature from any two received coded symbols | Equal-budget protection may eliminate the gain |
| Deadline-feasible interleaving | Permit only symbols available before the common decision deadline | Temporal diversity may eliminate the gain |
| Oracle routing | Exact regime knowledge, identical transmission budget | Upper bound on actionable routing value |
| Centralized coding | Report separately if sensor sharing is feasible, charging every exchange | Distributed-information assumption may be artificial |

For the redundancy control, each link carries two half-packet symbols. Enumerate the six unordered source pairs per link, giving at most \(6^3=216\) assignments before physical feasibility restrictions. Distinct same-sensor coded symbols may reconstruct a packet after any two arrive. Apply the existing frozen mask-utility table to recovered complete features.

This is an intentionally strong idealized redundancy control. Partial-feature inference and centralized joint coding require separate receiver assumptions.

### Mandatory interpretation

- If the empirical scheduler matches the proposed routing mechanism, preserve the scientific counterexample and withdraw any unsupported neural-scheduler novelty claim.
- If equal-budget redundancy dominates, terminate the proposed routing research direction.
- If reversal occurs only under negative reception correlations, terminate the broad positive-correlation claim.
- If a larger history window works only because regimes persist unrealistically long, report that dependence explicitly.
- Synthetic erasure regimes establish controlled feasibility. They cannot establish the prevalence of the phenomenon in operational wireless networks.

---

# 5. Final portfolio judgment

| Candidate | Most dangerous explanation | Disposition |
|---|---|---|
| Blind-1 | JPEG phase interacting with RAFT stride | DEFER |
| Blind-2 | Ordinary language-prior domination | KILL |
| Blind-3 | Binomial majority amplification | KILL |
| Blind-4 | Classical conditional expected-utility scheduling | **ADVANCE** |
| Blind-5 | Two-point derivative estimation variance | KILL |
| Blind-6 | Compulsory ambiguous Kalman updates | KILL |
| Blind-7 | PLC recovery dynamics and phonetic damage | DEFER |

**Advisor-ready statement for the sole authorized pilot**

> Even when sensor A is more useful than sensor B both alone and alongside sensor C, protecting B can improve inference. The reversal depends on an exact interaction between conditional redundancy and correlated packet reception. With the specified link marginals and nonnegative pairwise reception correlations, the reversal is impossible unless A's conditional advantage falls below half its standalone advantage. We can test that boundary using real wearable-sensor data and immediately determine whether classical redundancy makes the phenomenon operationally irrelevant.

That is a defensible three-minute scientific story with a meaningful negative outcome.

**Final authorization: `Blind-4` only. Maximum 15.0 CPU-min. ZERO locked confirmation holdouts. No second pilot authorized.**