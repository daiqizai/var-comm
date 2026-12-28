# R10-C — Four cross-domain research proposals

I would prioritize mechanisms that change **what information should be transmitted, when it should be transmitted, or whether the receiver should trust it**. Each proposal below has a distinctive experimental signature that could falsify the neuroscience-inspired explanation.

| ID | Imported mechanism | Communication setting | Predicted signature |
|---|---|---|---|
| **C1** | McGurk illusion and causal inference | Noisy speech + cleaner lip video | Third-category hallucination despite unchanged relative evidence |
| **C2** | Phonetic recalibration and selective adaptation | Speech + intermittent text | Increasing acoustic quality reverses the direction of subsequent errors |
| **C3** | Multistep saccadic planning | Vision-language transmission with finite feedback | A packet containing zero immediate answer information becomes the optimal first transmission |
| **C4** | Efference copy and sensory cancellation | Generative speech concealment + delayed text | Locally generated content becomes self-reinforcing false evidence after a critical burst length |

The biological mechanisms are grounded in public literature. The proposed communication mechanisms and quantitative predictions are research hypotheses. The numerical examples are analytical constructions, not experimental results.

---

# C1. The third-symbol catastrophe in asymmetric audiovisual communication

## 1. Source mechanism and scientific question

**Source mechanism — McGurk fusion and Bayesian causal inference.**

In the McGurk illusion, hearing `/ba/` while seeing a person articulate `/ga/` can produce the percept `/da/`. Computational models explain aspects of this phenomenon through inference over whether auditory and visual observations share a common cause. [Magnotti & Beauchamp, 2017](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005229).

**Scientific question**

> Can increasing the fidelity of an incongruent secondary modality cause a generative communication receiver to confidently reconstruct a third semantic symbol, and can we predict exactly where this failure occurs?

The practical setting is audiovisual speech transmission with independently compressed audio and mouth-region video. Video freezes, stale frames, or asynchronous packet recovery occasionally associate the wrong articulation with the current audio.

## 2. Phenomenon and quantitative prediction

Let \(a_y\) and \(v_y\) denote calibrated unimodal posterior probabilities over \(K\) phonetic categories.

Introduce a latent variable \(C\) indicating whether both observations originate from the same speech event, with prior probability \(\pi\).

Under uniform class priors and conditionally independent observations, a simple causal-inference receiver reconstructing the **auditory source** has scores

\[
s_y=a_y\left[(1-\pi)+\pi K v_y\right].
\]

The decoded category is \(\hat y=\arg\max_y s_y\).

For an auditory category \(b\) and a possible hallucinated category \(d\), the decision changes when

\[
\boxed{
\pi^*=
\frac{a_b-a_d}
{a_b-a_d+K(a_dv_d-a_bv_b)}
}
\]

provided \(a_b>a_d\) and \(a_dv_d>a_bv_b\).

### A discriminating numerical example

Consider four categories ordered as `/ba/`, `/da/`, `/ga/`, and an additional distractor.

\[
a=(0.72,0.26,0.01,0.01).
\]

Compare two visual evidence vectors:

| Condition | `/ba/` | `/da/` | `/ga/` | Other |
|---|---:|---:|---:|---:|
| \(V_1\) | .05 | .25 | .69 | .01 |
| \(V_2\) | .01 | .05 | .69 | .25 |

Both visual vectors have identical entropy, maximum confidence, winning category, and `/da/`-to-`/ba/` likelihood ratio.

Nevertheless,

\[
\pi_1^*=0.799,\qquad \pi_2^*=0.952.
\]

At \(\pi=0.9\), the causal-inference model predicts:

- \(V_1\) produces `/da/`, matching neither source.
- \(V_2\) produces `/ba/`, preserving the auditory source.

I verified these thresholds and decisions numerically.

The deeper empirical prediction is a **hallucination region** in the audio-rate, video-rate, and temporal-disparity space. Sufficiently strong evidence of different sources should eventually suppress integration.

**L2 causal contract.** The sender observes the original speech and video. The receiver observes compressed packets and their timing before emitting a phonetic token. Its decision is whether to integrate the visual evidence or preserve the auditory interpretation. A wrong emitted token incurs unit cost, with third-category errors separately identified.

## 3. Competing explanations

**H1 — Common-cause-dependent integration.**

The receiver implicitly estimates whether modalities belong together. Absolute cross-modal compatibility affects the decision even when relative category evidence remains fixed.

**H2 — Calibrated log-linear pooling.**

\[
p(y\mid A,V)\propto a_y^\alpha v_y^\beta.
\]

Allow \(\alpha,\beta\) to depend on channel quality, entropy and temporal lag.

For the constructed pair, H2 predicts identical `/da/` versus `/ba/` odds in both conditions.

Importantly, ordinary product fusion can already generate third-category errors. Observing a McGurk-like error alone would provide insufficient evidence for H1.

## 4. Decisive discriminating intervention

Change **only the allocation of visual probability mass among nonwinning categories**, using matched, fixed-length semantic posterior packets.

Hold constant:

- The auditory packet and visual winning category.
- Visual entropy and the relevant pairwise likelihood ratio.
- Forward budgets, for example 256 audio bits and 128 visual bits.
- Zero feedback and identical receiver inference operations.

First establish the intervention using constructed posterior packets. Then test whether naturally compressed audiovisual samples exhibit the predicted switching surface.

A held-out change in the `/da/` versus `/ba/` decision under this intervention rejects the specified H2.

## 5. Cheapest counterexample / killer baseline

Fit a small logistic classifier using unimodal scores, cross-modal disagreement and posterior overlap \(a^\top v\).

If this inexpensive classifier predicts the switching surface and prevents hallucinations as successfully as the structured causal model, the biological interpretation offers limited engineering value.

Another immediate falsifier is the absence of third-category errors beyond the rate already explained by ordinary pooling.

## 6. Public dataset and objective metric

- **Controlled experiments:** [Beauchamp Lab public audiovisual stimuli](https://openwetware.org/wiki/Beauchamp:Stimuli), including McGurk experiments.
- **Communication-scale validation:** [GRID audiovisual corpus](https://zenodo.org/records/3625687), using controlled same-speaker audiovisual mismatches and naturally occurring phonetic confusions.
- **Independent unit:** held-out speaker, with source clips nested within speaker.

Primary metric:

\[
\mathrm{TCHR}=
P(\hat Y\notin\{Y_A,Y_V\}\mid Y_A\neq Y_V).
\]

Also report auditory-source phoneme error rate, calibration error, and the proportion of confident third-category errors.

**Research payoff:** A source-side semantic codec that identifies dangerous secondary-modality refinements and allocates bits to event-binding information when that prevents more errors than additional visual detail.

---

# C2. When clearer speech makes future semantic decoding worse

## 1. Source mechanism and scientific question

**Source mechanism — Phonetic recalibration versus selective adaptation.**

Human listeners exposed to ambiguous speech paired with written labels can subsequently categorize ambiguous sounds toward those labels. Repeated exposure to clear exemplars can produce an opposite, repulsive aftereffect.

This sign reversal has been studied directly in [phonetic recalibration by text](https://link.springer.com/article/10.3758/s13414-015-1034-y) and [reading-induced changes in auditory representations](https://www.nature.com/articles/s41598-017-05356-3).

**Scientific question**

> Can the acoustic quality of earlier speech-text packets reverse the direction of semantic errors during a later text-channel outage, even when the current received audio is identical?

The target application is streaming speech communication with occasional reliable subtitles, a persistent generative receiver, and intermittent subtitle erasures.

## 2. Phenomenon and quantitative prediction

Consider two phonetic categories \(B,D\), with signed acoustic evidence \(x_t\) and text label \(z_t\in\{-1,+1\}\).

Introduce a persistent perceptual bias \(b_t\):

\[
b_{t+1}
=
\rho b_t+
z_t[\alpha(1-u_t)-\beta u_t],
\]

where:

- \(u_t\in[0,1]\) measures acoustic certainty.
- \(\alpha\) controls text-driven recalibration.
- \(\beta\) controls selective adaptation.
- \(\rho\) controls memory persistence.

The decoder chooses \(D\) when

\[
x_t+b_t>0.
\]

After \(N\) identical-label exposures with acoustic certainty \(u\),

\[
b_N=
z[\alpha-(\alpha+\beta)u]
\frac{1-\rho^N}{1-\rho}.
\]

Consequently, the predicted crossover is

\[
\boxed{u^*=\frac{\alpha}{\alpha+\beta}}.
\]

| Earlier exposure | Later identical ambiguous audio |
|---|---|
| Ambiguous speech + reliable text indicating \(D\) | Increased probability of \(D\) |
| Clear speech + reliable text indicating \(D\) | Decreased probability of \(D\) |
| Exposure near \(u^*\) | Approximately zero aftereffect |

The model predicts a **directional reversal**, stronger than a generic increase in error under degraded transmission.

The particular state equation is a proposed engineering abstraction. Its parameters and crossover must be estimated empirically.

**L2 causal contract.** During the first \(N\) packets, the receiver observes compressed speech and reliable text. During the subsequent probe, text is erased. The receiver must emit the current word using its retained state and the current audio. The cost is an incorrect word or command. All probe inputs are identical across paired conditions.

## 3. Competing explanations

**H1 — Competing adaptation processes.**

Ambiguity-driven recalibration and clear-exemplar adaptation accumulate with opposing signs.

**H2 — Conventional posterior updating.**

A calibrated speech-text receiver accumulates category counts, lexical priors or reliability-weighted evidence. Repeated indications of \(D\) should increase its subsequent probability or eventually saturate.

A conventional fixed-memory receiver predicts no aftereffect after the evidence window expires.

The central discriminator is whether the aftereffect crosses zero as earlier acoustic certainty increases.

## 4. Decisive discriminating intervention

Manipulate **only the acoustic certainty of the exposure packets**.

For every paired trial:

- Use the same original utterances, text labels and exposure order.
- Transmit the same fixed-length audio and text packets, for example 512 and 16 bits per exposure.
- Change the prescribed acoustic noise level after encoding.
- Apply the same text erasure to the probe.
- Replay the exact same probe waveform.
- Use identical model weights, context lengths, decoding steps and zero feedback.

Estimate

\[
\Delta(u)=
P(\hat Y=D\mid D\text{-exposure},u)
-
P(\hat Y=D\mid B\text{-exposure},u).
\]

The key preregistered outcome is

\[
\Delta(u_{\mathrm{low}})>0,\qquad
\Delta(u_{\mathrm{high}})<0.
\]

Test this first in an existing stateful generative receiver. Explicitly programming the proposed equation into the receiver would only demonstrate that the equation behaves as designed.

## 5. Cheapest counterexample / killer baseline

Use a conventional online acoustic classifier with:

- Running speaker normalization.
- Exponential moving-average phoneme prototypes.
- A freely fitted acoustic contrast term.

Simple normalization can generate repulsive aftereffects. If it explains the exposure-duration curve, direction reversal and speaker transfer, a specialized dual-process account is unnecessary.

A memory-reset receiver is also a critical baseline for establishing whether adaptation provides any net communication benefit.

## 6. Public dataset and objective metric

- **Primary:** [GRID](https://zenodo.org/records/3625687), exploiting its spoken letter positions and word alignments.
- **Controlled phonetic validation:** [Consonant Challenge Corpus](https://zenodo.org/records/3538223), containing consonant recordings across multiple vowel contexts and speakers.
- **Independent unit:** speaker, with exposure/probe sequences sampled independently across speakers.

Primary metrics:

1. Exact letter or consonant error on naturally labeled probes.
2. Signed aftereffect \(\Delta(u)\).
3. Estimated category-boundary displacement.
4. Number of subsequent packets required for the bias to decay by half.

Synthetic intermediate phonetic stimuli should be used to measure boundary displacement. Naturally labeled utterances should determine semantic error rates.

**Research payoff:** A streaming codec that budgets bits according to both immediate reconstruction quality and the future effect of present packets on receiver state.

---

# C3. Spend the first packet on something that cannot answer the question

## 1. Source mechanism and scientific question

**Source mechanism — Multistep saccadic planning and foveated active sensing.**

Visual search research distinguishes greedy fixation selection from planning multiple eye movements jointly. An initial fixation may be valuable because it determines where the next fixation should occur. [Multistep planning of eye movements in visual search](https://www.nature.com/articles/s41598-018-37536-0).

**Scientific question**

> Under a strict two-packet vision-language budget, when should a receiver request a region containing zero information about the answer because it identifies which region to request next?

This is a natural setting for a remote camera, a bandwidth-constrained visual encoder and a receiver-side vision-language model.

## 2. Phenomenon and quantitative prediction

Construct a scene containing four peripheral objects with independent binary attributes:

\[
Z_1,\ldots,Z_4\overset{iid}{\sim}\operatorname{Bernoulli}(1/2).
\]

A central visual marker identifies a uniformly selected object \(J\).

The receiver must answer:

> “Does the object indicated by the central marker have a metallic surface?”

The correct answer is

\[
Y=Z_J.
\]

The first important property is

\[
\boxed{I(Y;J)=0}.
\]

The marker reveals nothing directly about the answer.

Suppose a local visual packet can reveal one object attribute or an estimate \(\hat J\) of the marker, with

\[
P(\hat J=J)=q,\qquad q\geq 1/4,
\]

and symmetric identification errors.

### Strategy A — Greedy or fixed-region transmission

Observing one peripheral object gives accuracy

\[
P_{\mathrm{greedy}}=\frac14+\frac34\frac12
=\frac58.
\]

In this construction, two predetermined peripheral observations also yield \(5/8\) expected accuracy, because disagreements leave the answer uncertain.

### Strategy B — Planned active transmission

First obtain the marker. Then request object \(\hat J\).

\[
P_{\mathrm{active}}
=q+(1-q)\frac12
=\frac12+\frac q2.
\]

| Marker reliability \(q\) | Best fixed two-region accuracy | Planned accuracy |
|---:|---:|---:|
| 0.25 | 62.5% | 62.5% |
| 0.50 | 62.5% | 75% |
| 0.80 | 62.5% | 90% |
| 1.00 | 62.5% | 100% |

I verified these values by enumerating the possible object configurations and requests.

### A sharp transition under burst erasure

Let \(p\) be the delivery probability of the second packet. The first packet is reliably received.

Then

\[
P_{\mathrm{active}}=\frac12+\frac{pq}{2}.
\]

The optimal first fixation switches when

\[
\boxed{pq>\frac14}.
\]

Below this threshold, spending the first packet on a directly informative object is preferable. Above it, the marker becomes more valuable.

**L2 causal contract.** The receiver knows the language query. The camera supplies requested local visual packets. After observing the first packet, the receiver sends a finite-bit second-region request. It must commit to a binary answer after the second delivery deadline. An incorrect answer costs one.

## 3. Competing explanations

**H1 — Nonmyopic active sensing.**

The first packet's utility includes its effect on the next sensing decision.

\[
V_2(r)=
\mathbb E_{o_r}
\left[
\max_{r'}V_1(r'\mid o_r)
\right].
\]

**H2 — Independent rate-distortion allocation or greedy task information.**

Choose regions based on visual reconstruction gain, current answer entropy reduction or immediate mutual information:

\[
r^*=\arg\max_r I(Y;O_r).
\]

Under H2, the marker loses to each directly informative peripheral region.

This is a case where even a task-aware, information-greedy encoder can make the wrong first decision.

## 4. Decisive discriminating intervention

Change **only whether the second request may depend on the first observation**.

| Resource | Nonadaptive | Adaptive |
|---|---:|---:|
| Forward packets | 2 × 256 bits | 2 × 256 bits |
| Feedback | 2 × 3 bits | 2 × 3 bits |
| Visual encoder calls | 2 | 2 |
| Receiver decision deadline | Identical | Identical |
| Channel realization | Paired | Paired |

The nonadaptive receiver commits to both requests before receiving the first packet. Both policies execute the same scoring computations, with the nonadaptive action locked in advance.

Measure the accuracy difference across preregistered \(p,q\) conditions.

The analytical ceiling assumes local, region-addressable visual packets. An unrestricted encoder with access to the language query and complete scene could simply transmit the answer, invalidating that ceiling.

## 5. Cheapest counterexample / killer baseline

Three baselines are essential:

- An exact two-step Bayesian planner.
- A camera-side VLM that directly solves the task whenever the deployment permits it.
- A learned global semantic descriptor using the same forward budget.

The exact Bayesian planner is especially important. The contribution must be a scalable approximation, robustness result or communication characterization beyond rediscovering established sequential decision theory.

## 6. Public dataset and objective metric

**Ideal dataset:** [CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/), which provides scene graphs, object attributes, spatial relations and executable question programs.

Construct controlled composite scenes from its objects, then generalize to ordinary relational questions without explicit central markers.

- **Independent unit:** original scene, with all derived questions and variants grouped together.
- **Primary metric:** exact answer accuracy.
- **Secondary metrics:** adaptive accuracy gain, wrong-region request probability and empirical transition location.

**Research payoff:** A finite-feedback semantic communication theory for deciding when information that controls future sensing is worth more than information that directly answers the current question.

---

# C4. When generative packet concealment becomes its own false evidence

## 1. Source mechanism and scientific question

**Source mechanism — Efference copy and negative-image cancellation.**

Biological systems predict and suppress the sensory consequences of their own actions. Electrosensory systems provide particularly concrete examples in which learned negative images cancel predictable self-generated inputs, preserving sensitivity to external signals. [Review of neural sensory-prediction mechanisms](https://www.annualreviews.org/content/journals/10.1146/annurev-physiol-021115-105003).

Related predictive mechanisms have been investigated during [human speech production](https://pubmed.ncbi.nlm.nih.gov/21625532/).

**Scientific question**

> Can a multimodal generative receiver distinguish information it invented during a packet outage from information actually supplied by the sender, and does failing to maintain this distinction create a critical burst length beyond which correct incoming evidence cannot repair the reconstruction?

Consider a streaming speech-text system that generates missing speech segments and then feeds its continuous reconstructed stream into subsequent contextual decoding.

## 2. Phenomenon and quantitative prediction

Suppose a receiver generates a provisional phonetic interpretation \(s\in\{-1,+1\}\) during an erasure burst.

Each locally produced segment contributes effective evidence \(\gamma s\) to the receiver's persistent contextual state:

\[
h_{t+1}=\rho h_t+\gamma s.
\]

After \(n\) consecutive generated segments,

\[
h_n=\gamma s\frac{1-\rho^n}{1-\rho}.
\]

A genuine delayed text packet subsequently provides corrective evidence of magnitude \(m\) opposing \(s\).

The wrong interpretation survives whenever

\[
\gamma\frac{1-\rho^n}{1-\rho}>m.
\]

The corresponding continuous crossover is

\[
\boxed{
n^*=
\frac{\log[1-m(1-\rho)/\gamma]}{\log\rho}
}
\]

when \(0<m(1-\rho)/\gamma<1\).

For example, let \(\rho=0.9,\gamma=0.4,m=1.5\).

The accumulated false evidence is approximately \(1.376\) after four missing segments and \(1.638\) after five. The model therefore predicts a wrong-decision transition at the fifth segment.

### Proposed mechanism

Provide the receiver with an internal copy of each generation action \(g_t\). Predict its contribution to the future perceptual state and suppress that contribution:

\[
h_{t+1}
=
\rho h_t+
\phi(r_t)
-
\lambda\widehat{\phi}_{\mathrm{self}}(g_t).
\]

Here \(r_t\) can contain both genuine and generated material, for example after crossfading or overlapping codec reconstruction.

The most interesting case is partial mixing, where discarding an entire time step also discards genuine evidence.

**L2 causal contract.** The sender transmits genuine audio and an independently delayed text stream. The receiver knows its own concealment actions and packet arrival times. Upon receiving corrective text, it must retain or revise its provisional word before a fixed commitment deadline. A wrong final command costs one.

## 3. Competing explanations

**H1 — Self-generated sensory contamination.**

The receiver repeatedly treats its own generated content as additional external evidence. The precise semantic identity of its earlier hallucination causally determines later errors.

**H2 — Conventional missing-data inference.**

A calibrated decoder conditions only on received observations and marginalizes missing data. Locally sampled reconstructions provide no independent evidence about the source.

Under this baseline, changing the sampled concealment content while preserving all genuine evidence should leave the final posterior invariant, apart from numerical approximation or sampling variance.

## 4. Decisive discriminating intervention

Change **only the semantic identity of the provisional concealment**.

Replay the same received packet trace twice:

- In one replay, the receiver provisionally generates “left.”
- In the other, it provisionally generates “right.”

Preserve all external audio, corrective text, erasure positions, generation duration and subsequent genuine observations.

Use the same number of forward bits, zero feedback, equal-length generations, fixed decoding steps and identical final decision deadlines.

Define the causal dependence score

\[
S(n)=
P(\hat Y=+\mid do(g=+),R)
-
P(\hat Y=+\mid do(g=-),R),
\]

where \(R\) denotes the fixed genuine received evidence.

H1 predicts increasing \(S(n)\) with burst length. H2 predicts \(S(n)\approx0\).

The intervention should also test whether cancellation reduces \(S(n)\) while preserving sensitivity to genuinely received speech.

## 5. Cheapest counterexample / killer baseline

**A one-bit internal provenance mask per generated token.**

If the decoder can exclude locally generated tokens from its evidence cache, ordinary missing-data handling may completely solve the problem.

Additional strong baselines include:

- Separate generative and recognition caches.
- Decoder-state rollback after delayed packet arrival.
- Conventional erasure-aware Bayesian smoothing.

Efference-copy-style subtraction is worth pursuing only if it outperforms these baselines when generated and received signals mix inside the receiver state.

## 6. Public dataset and objective metric

- **Controlled command experiments:** [Google Speech Commands](https://www.tensorflow.org/datasets/catalog/speech_commands), especially opposing commands such as *left/right* and *up/down*.
- **Continuous speech validation:** [LibriSpeech](https://www.openslr.org/12/), with independently packetized transcript information.
- **Independent unit:** speaker, with paired concealment replays nested inside the original utterance.

Primary metrics:

\[
\mathrm{CorrectionFailure}(n)=
P(\hat Y\neq Y\mid \text{correct delayed text},n).
\]

Also measure \(S(n)\), exact command error, word error rate, and time to recover from an incorrect provisional reconstruction.

**Research payoff:** A principled separation between generating plausible missing content for playback and accumulating trustworthy evidence for subsequent semantic decisions.

---

# Comparative assessment

| Criterion | C1 | C2 | C3 | C4 |
|---|---|---|---|---|
| Mathematical tractability | High | High | Very high | High |
| Distinctive biological transfer | High | Very high | High | Very high |
| Cheapest initial experiment | Posterior intervention | Stateful ASR replay | Synthetic scene enumeration | Concealment replay |
| Strongest classical challenger | Compatibility-aware fusion | Online normalization | Bayesian planning | Provenance masking |
| Main research risk | Generic nonlinear fusion suffices | AI exhibits no sign reversal | Established decision theory suffices | Simple masking solves it |
| Communication-theory potential | High | High | Very high | High |
| Generative AI relevance | Very high | High | High | Very high |

## Recommended priority

**First — C1, third-symbol catastrophe.** The strongest overall combination of audiovisual communication, measurable hallucination, mathematical structure and inexpensive falsification.

**Second — C4, self-generated false evidence.** The strongest connection to modern generative receivers. Its cheapest baseline should be tested immediately because it could eliminate much of the proposed research problem.

**Third — C3, zero-information first packet.** The clearest analytical foundation and most explicit finite-feedback transition. The research challenge is extending the result beyond the constructed local-observation model.

**Fourth — C2, adaptation sign reversal.** The highest-risk biological transfer, with substantial scientific value if unmodified streaming AI receivers exhibit the predicted reversal.

A common principle connects all four proposals:

\[
\boxed{
\text{Semantic value of a packet}
=
\text{immediate decision benefit}
+
\text{effect on future receiver decisions}.
}
\]

That principle creates room for communication research beyond independent per-modality rate-distortion optimization, while keeping every channel model simple.

These proposals were developed from first-principles reasoning and public scientific literature without inspecting project files or external codebases. Their novelty relative to the complete semantic-communication literature remains to be established through a dedicated prior-art review.