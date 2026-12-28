# R2-B — Three cross-domain research directions

My strongest recommendation is **retrospective identity binding for multi-object video**. It offers a particularly interesting separation between what the camera can observe and what the receiver needs to infer. The two audio directions investigate different mechanisms, one concerning how humans interpret speech and the other how they perceive reconstruction errors.

| Priority | Research question | Imported mechanism | Modality | Layer |
|---|---|---|---|---|
| 1 | Can future observations repair past identities without transmitting future frames? | Retrospective smoothing and identity binding | Multi-object video | L2 |
| 2 | Can losing one audio packet change the optimal representation of another? | Auditory forward masking | Audio | L2 |
| 3 | Should a speech encoder deliberately exaggerate secondary phonetic cues? | Rational Speech Acts and hyperarticulation | Speech | L1 |

All three are first-principles research hypotheses. I have conducted no searches, file reads, or experiments. Their survival against strong baselines remains an empirical question. Each proposal includes an early termination criterion specifically designed to prevent another Round-1 failure.

---

# 1. Communicating the past using the future

### Can a camera transmit evidence that retrospectively repairs identity switches, without knowing whom the receiver is tracking?

**Imported mechanism:** Multi-object Bayesian smoothing, retrospective identity binding, object permanence.

**Modality:** Multi-object video tracking.

**Layer:** L2 — deadline-aware source representation.

## 1.1 Core phenomenon

Consider two similarly dressed dancers crossing.

Immediately after the crossing, their identities are ambiguous. Several frames later, one dancer exposes a distinctive appearance feature or resumes a characteristic movement.

A conventional remote tracking system might transmit:

- More accurate current-frame features.
- A higher-quality crop after separation.
- The camera's estimated identity assignment.
- Additional protection for earlier tracking packets.

There is another possibility. The camera could use subsequent observations to construct a compact representation of **how the earlier identity hypotheses should be revised**.

The receiver possesses a private reference embedding of the person it wants to track. The camera does not know that embedding.

### Counterintuitive prediction

Under a finite playback deadline, a camera can sometimes improve tracking by postponing some transmission until after an ambiguous event, even though postponement increases the probability of missing the deadline.

More importantly, the best subsequent observation to communicate may be one that distinguishes competing historical trajectories, even when it is a relatively poor standalone identification image.

The scientific question is whether **evidence for revising an association** has a more compressible representation than evidence for reconstructing individual objects.

## 1.2 L2 observability

| Component | Information available | When available |
|---|---|---|
| Camera | Raw video, frozen appearance embeddings, detected boxes, motion histories | Causally through current frame |
| Camera | Estimated distribution over competing track associations | Updated every frame |
| Camera | Packet delivery-time distribution and remaining deadline | Before encoding |
| Camera | Receiver's private target exemplar | Never |
| Receiver | Private enrollment embedding from an earlier, separate observation | Before transmission |
| Receiver | Common detection stream and previously received appearance evidence | As delivered |
| Receiver | Delayed association evidence | Only upon arrival |
| Channel | Random packet delay or erasure | Realized after transmission |
| AI decision | Encode immediate appearance, wait for a more informative observation, or encode retrospective association evidence | At each transmission opportunity |
| Wrong decision cost | Identity switch, wrong-person tracking, incorrect historical localization, or missed correction deadline | At playback deadline |

The common detection stream must be charged equally to every method. No ground-truth identities are supplied to the encoder.

## 1.3 Competing explanations

**H1 — Retrospective relational evidence**

The useful representation is a query-dependent likelihood update over competing trajectories. It must encode both appearance differences and uncertainty about how future observations correspond to past objects.

**H2 — Ordinary multi-frame feature aggregation**

Future frames help simply because they provide additional appearance samples. Conventional temporal pooling, a stronger tracker, or a better future crop should capture essentially all the benefit.

## 1.4 Discriminating intervention and minimal math

Consider two historical candidates \(A,B\) and two later observations \(u,v\).

Let

\[
\alpha=P(A\rightarrow u,\;B\rightarrow v\mid V_{1:s})
\]

denote the camera's estimated association probability.

Given the receiver's private reference \(q\), define the later appearance contrast

\[
z(q)=\beta q^\top(f_u-f_v).
\]

Under a simplified symmetric two-hypothesis model, the retrospective log-likelihood update is

\[
\Delta(q)=
\log
\frac{\alpha e^{z(q)}+1-\alpha}
{(1-\alpha)e^{z(q)}+\alpha}.
\]

This has three important properties:

- When \(\alpha=0.5\), even excellent future appearance evidence provides no historical identity information.
- When \(\alpha\rightarrow1\), the update approaches ordinary appearance contrast.
- Under uncertain association, strong appearance evidence should saturate rather than produce unlimited confidence.

The proposed encoder distills this update into a small learned message:

\[
m=E_\theta(V_{t:s}),\qquad
\widehat{\Delta}(q)=D_\phi(m,q).
\]

Training uses frozen appearance features, track association hypotheses, and a bank of reference queries from training sequences.

The target is the **function of an unseen receiver query**, rather than a reconstructed frame or a single predicted identity.

### Why direct coding and FEC may miss it

A one-bit permutation can communicate the camera's preferred assignment, but it cannot generally communicate how strongly different private reference embeddings support competing identities.

FEC can protect an existing assignment or appearance representation. It cannot recover discriminative evidence that was absent when that representation was produced.

However, a carefully designed direct coder could transmit quantized appearance differences and association confidence. In the binary model above, this is essentially sufficient.

**That is the strongest baseline and an essential falsifier.** The learned mechanism must demonstrate additional value on multi-person crossings, uncertain associations, long occlusions, or multimodal trajectory hypotheses.

### Critical intervention

Hold the future appearance observations fixed while changing the reliability of their temporal association.

Compare:

1. Ordinary pooled appearance.
2. Hard retrospective association.
3. Quantized appearance differences plus explicit association confidence.
4. Learned query-conditioned retrospective evidence.

Then repeat with the receiver's reference embedding revealed to the camera.

H1 predicts that the advantage over direct identity coding should shrink substantially when the camera knows the query.

That interaction is more scientifically informative than a generic tracking improvement.

## 1.5 Cheapest falsification probe

**Dataset:** DanceTrack.

Use frozen person appearance and visual foundation-model embeddings with a conventional motion tracker.

1. Identify naturally occurring crossings and occlusions using predicted track uncertainty.
2. Construct receiver reference embeddings from temporally separate, visible observations.
3. Extract real candidate trajectories over short windows.
4. Evaluate historical target association using a small fixed lag.
5. Compare equal-budget messages at 32, 64, and 128 bits per ambiguity event.

Include:

- Quantized individual embeddings.
- Quantized embedding differences.
- Best available crop under the same budget.
- Camera-side hard identity decisions.
- Calibrated soft association probabilities.
- Temporal pooling and fixed-lag smoothing.
- Forward protection of the strongest immediate representation.
- Delayed direct coding with exactly the same delivery opportunities.

Start with an **error-free, equal-bit representation experiment** before introducing channel delay.

**Kill criterion:** If conventional compressed tracklet features plus explicit association probabilities match the proposed representation across held-out sequences, abandon the new representation claim.

If the representation survives, introduce deadline-dependent packet delivery.

## 1.6 Ideal evaluation

| Item | Specification |
|---|---|
| Primary dataset | DanceTrack |
| External validation | MOT17 or MOT20 |
| Independent statistical unit | Video sequence |
| Primary metric | Target association negative log-likelihood at deadline |
| Tracking metrics | IDF1, HOTA association accuracy, identity switches |
| Historical metrics | Duration of incorrect identity, retrospective repair accuracy |
| Reliability metrics | Calibration, confident wrong-person assignments |
| Channel metrics | Delivered bits, deadline misses, tracking quality versus delay |

Evaluate the full candidate population, including target-absent cases. Ground truth should only determine evaluation outcomes and training supervision.

## 1.7 AI/source-side scope check

The research contribution would center on:

- Learning compressed representations of uncertain trajectory hypotheses.
- Query-conditioned embedding distillation.
- Differentiable association evidence.
- Temporal source encoding under finite deadlines.

The channel requires only an erasure or delay simulator.

**Three-minute thesis:** A camera can know what happened later without knowing whom the receiver cares about. Can it communicate a compact revision to the receiver's understanding of the past?

---

# 2. The missing masker problem

### Can losing one audio packet make an otherwise optimal reconstruction of the next packet perceptually wrong?

**Imported mechanism:** Auditory forward masking, spectrotemporal masking, context-dependent perceptual thresholds.

**Modality:** Speech and general audio.

**Layer:** L2 — receiver-state-dependent neural audio encoding.

## 2.1 Core phenomenon

A loud acoustic event can temporarily reduce the audibility of certain subsequent sounds. Audio compression can exploit such masking when deciding which errors are tolerable.

Now consider packet loss.

```text
Source audio       [ Loud transient ] [ Quiet acoustic detail ]
                              ↓
Receiver A         [ Loud transient ] [ Compressed detail     ]
Receiver B         [ Packet loss    ] [ Compressed detail     ]
```

Both receivers obtain exactly the same second packet.

Nevertheless, the reconstruction error in that packet may become considerably more audible to Receiver B because its preceding masker disappeared or was altered by concealment.

The distortion introduced by the second packet therefore depends on what the receiver heard previously.

### Counterintuitive prediction

Two equal-rate neural codec reconstructions can reverse their perceptual ranking solely because an earlier packet was lost.

The optimal response to a previous packet loss may sometimes be to change the **spectral structure of the next reconstruction error**, even when its total distortion increases.

This is distinct from simply protecting the missing packet more strongly.

## 2.2 L2 observability

| Component | Information available | When available |
|---|---|---|
| Encoder | Original waveform and candidate neural codec reconstructions | Before transmission |
| Encoder | Original preceding masker and expected concealment waveform | Before transmission |
| Encoder | Previous packet delivery acknowledgement | With finite feedback delay |
| Encoder | Current packet delivery outcome | Unknown |
| Decoder | Actual received waveform and concealment history | At playback |
| Listener | Actual acoustic history and resulting auditory masking state | Continuously |
| Channel | Independent or burst packet erasures | Per packet |
| AI decision | Select a different equal-rate latent reconstruction according to predicted receiver masking state | Before transmitting current packet |
| Wrong decision cost | Audible artifacts, exposed quantization noise, lost phonetic detail, or unnecessary expenditure of bits | During playback |

Feedback is optional in the first experiment. Any feedback-enabled result must include its cost and delay.

## 2.3 Competing explanations

**H1 — Perceptual state dependence**

Packet loss changes the listener's auditory masking state. Consequently, the perceptually optimal quantization error for a successfully delivered packet depends on previous reception outcomes.

**H2 — Conventional codec error propagation**

The apparent effect comes from neural decoder memory, predictor mismatch, concealment discontinuity, or ordinary error accumulation.

If H2 explains the result, conventional state synchronization or improved packet-loss concealment should remove the advantage.

## 2.4 Discriminating intervention and minimal math

Let \(k\) index auditory frequency bands and \(h\) represent the acoustic history received by the listener.

A simplified perceptual distortion model is

\[
D(y,\hat y\mid h)
=
\sum_k
\frac{|E_k(y,\hat y)|^2}
{\epsilon+T_k(h)},
\]

where \(T_k(h)\) is the history-dependent masking threshold.

Consider two equal-rate neural codec reconstructions \(a,b\), with squared error in two bands:

\[
e_a=(9,1),\qquad e_b=(1,4).
\]

With a preceding masker producing effective denominators \((10,1)\),

\[
D_a=1.9,\qquad D_b=4.1.
\]

Without that masker, using denominators \((1,1)\),

\[
D_a=10,\qquad D_b=5.
\]

The preferred reconstruction reverses.

This example establishes a possible mechanism. Real auditory measurements must establish whether the reversal is sufficiently frequent and large.

### AI mechanism

Use a frozen neural audio codec and generate several admissible equal-rate latent candidates through RVQ token substitutions or small beam searches.

Train a lightweight model to predict the perceptual cost of each candidate conditioned on:

- Original audio.
- Reconstructed audio.
- Estimated preceding received waveform.
- Predicted concealment state.
- Time since the masker.

The encoder selects the candidate with the lowest expected perceptual cost.

Neither the codec backbone nor the channel needs substantial modification.

### Why direct coding and FEC may miss it

Ordinary rate-distortion coding chooses a representation based on an assumed acoustic history.

A history-independent encoder achieves

\[
R_{\mathrm{fixed}}
=
\min_c\mathbb E_H[D(c,H)].
\]

An encoder with reliable knowledge of receiver history can achieve

\[
R_{\mathrm{adaptive}}
=
\mathbb E_H[\min_cD(c,H)].
\]

Therefore,

\[
R_{\mathrm{fixed}}-R_{\mathrm{adaptive}}\geq0,
\]

with strict improvement possible when reconstruction rankings reverse.

FEC reduces the probability that the masker disappears. It does not necessarily eliminate the consequences of residual masking-state uncertainty.

The experiment must compare the adaptive gain against the benefit of spending every feedback and adaptation bit on forward protection, retransmission, or improved audio coding.

### Critical intervention

Construct playback stimuli in which the reconstructed target waveform is **identical across acoustic-history conditions**.

Manipulate only the preceding audio:

- Original masker.
- Lost masker replaced by silence.
- Real neural concealment output.
- Energy-matched masker in a different frequency band.
- The same masker separated by a longer temporal gap.

H1 predicts effects specific to spectral overlap and temporal separation.

H2 cannot explain a ranking reversal caused purely by changing preceding playback context while keeping the target reconstruction fixed.

## 2.5 Cheapest falsification probe

Use real LibriSpeech utterances containing natural stop releases, fricatives, loud-to-quiet transitions, and abrupt energy changes.

1. Encode with a frozen neural codec.
2. Generate several same-length RVQ alternatives for each target segment.
3. Find candidate pairs with different distributions of reconstruction error across frequency bands.
4. Perform the controlled acoustic-history intervention.
5. Conduct a blinded, paired human listening experiment.

A small initial experiment could use approximately 100 selected real excerpts, followed by a held-out, unselected sample measuring how common the phenomenon actually is.

Do the perceptual experiment **before implementing feedback or training an adaptive encoder**.

**Kill criterion:** If human preferences do not exhibit reproducible context-dependent reversals, or the reversals disappear after controlling for decoder memory and boundary artifacts, terminate the direction.

A reversal predicted only by the proposed masking metric is insufficient evidence.

## 2.6 Ideal evaluation

| Item | Specification |
|---|---|
| Primary dataset | LibriSpeech |
| Extension | Real environmental audio or music-free sound-event recordings |
| Independent statistical unit | Speaker, with listener effects modeled separately |
| Primary metric | Human preference reversal and artifact detection rate |
| Semantic metrics | Phoneme confusion, consonant identification, word recognition under equal playback conditions |
| Perceptual metrics | Human quality ratings, artifact localization accuracy |
| Channel metrics | Quality at equal total bits, feedback delay, burst length |
| Required baselines | Frozen neural codec, stronger codec rate, PLC, FEC, retransmission, history-independent latent search |

A clean system-level experiment should compare three cases:

- No feedback, robust encoding under uncertain receiver history.
- Finite feedback, receiver-history-conditioned encoding.
- Equal-cost forward-only protection.

## 2.7 AI/source-side scope check

The main technical work concerns:

- Neural codec latent-space search.
- Learned context-conditioned perceptual distortion.
- Modeling actual reconstructed receiver history.
- Robust source representation under uncertain perceptual conditions.

This direction has a particularly clean causal experiment and a relatively inexpensive negative result.

**Three-minute thesis:** Audio compression exploits sounds that hide errors. A communication channel can erase the sound doing the hiding while delivering the hidden errors perfectly. How should a neural codec respond?

---

# 3. The hyperarticulating neural speech codec

### Should an encoder change how a word is pronounced to preserve its meaning through a noisy channel?

**Imported mechanism:** Rational Speech Acts, listener-aware production, phonetic cue trading, human hyperarticulation.

**Modality:** Speech and spoken commands.

**Layer:** L1 — channel-aware generative speech representation.

## 3.1 Core phenomenon

Human speakers can adapt their articulation when they anticipate misunderstanding.

A particularly interesting possibility is that they redistribute evidence across acoustic cues. For example, a listener may use vowel duration alongside consonant acoustics to distinguish words differing in final voicing.

A conventional neural speech codec seeks to reconstruct the original pronunciation as accurately as possible within its bitrate.

A pragmatic neural encoder could instead choose a nearby, natural pronunciation that makes the intended word easier to distinguish after channel corruption.

```text
Original speech
      ↓
Frozen speech recognizer
      ↓
Identify plausible competing interpretations
      ↓
Generate natural, equal-rate acoustic alternatives
      ↓
Simulate channel corruption and listener inference
      ↓
Transmit the pronunciation with lowest expected misunderstanding
```

### Counterintuitive prediction

A reconstruction that is slightly less faithful to the original pronunciation can produce more reliable human understanding at the same bitrate.

More specifically, the optimal modification should depend on **which competing word is likely to replace the intended word**.

That competitor dependence is the central scientific claim.

## 3.2 Competing explanations

**H1 — Listener-aware contrastive production**

The encoder benefits from identifying a specific competing interpretation and strengthening the acoustic cues that distinguish it from the intended interpretation.

**H2 — Generic speech enhancement**

Increasing clarity, emphasizing consonants, slowing local speech, or reducing noise improves recognition regardless of which competing interpretation is present.

Under H2, generic enhancement or conventional importance-weighted coding should perform equally well.

## 3.3 Discriminating intervention and minimal math

Let \(x\) be the original speech and \(p_x(w)\) a clean-speech teacher's distribution over plausible words.

Let \(c\) denote a candidate neural codec representation and \(C_\gamma\) a simple channel with condition \(\gamma\).

A pragmatic encoder could minimize

\[
\mathcal L(c)
=
\mathbb E_{C_\gamma}
\left[
D_{\mathrm{KL}}
\left(
p_x(w)\,\Vert\,
p_L(w\mid C_\gamma(c))
\right)
\right]
+
\lambda D_{\mathrm{speech}}(x,\hat x_c),
\]

subject to equal transmitted length.

Here \(p_L\) is an ensemble of frozen listener models. The speech distortion term constrains speaker identity, naturalness, timing, and prosody.

At deployment, the encoder receives no ground-truth transcript.

### The important intervention

Suppose the intended acoustic segment has two plausible competitors.

- Competitor A differs primarily in voicing.
- Competitor B differs primarily in place of articulation.

Generate three equal-rate alternatives:

1. A modification targeting competitor A.
2. A modification targeting competitor B.
3. A generic clarity enhancement.

Match the modifications for acoustic distance, loudness, duration, and naturalness as closely as possible.

Evaluate the interaction

\[
I=
[U(c_A,A)-U(c_B,A)]
-
[U(c_A,B)-U(c_B,B)],
\]

where \(U\) measures listener recognition utility under the indicated competitor context.

H1 predicts a positive interaction when modifications are correctly targeted.

H2 predicts a much smaller interaction, with the generally clearer alternative performing well across contexts.

Use naturally occurring real-word contrasts and independent human listeners to prevent an ASR-specific adversarial effect from becoming the result.

### Why equal-bit direct coding and FEC may miss it

Consider a word distinguished by two acoustic cues:

\[
s=w_1a_1+w_2a_2.
\]

If the channel frequently removes the first cue, the surviving evidence becomes

\[
s_{\mathrm{loss}}=w_2a_2.
\]

A pragmatic encoder may strengthen \(a_2\) through a permissible change in articulation.

Conventional FEC attempts to preserve the original \(a_1\). Generic source coding attempts to preserve both original cues. Pragmatic coding changes the realization of the evidence itself.

There is no universal advantage here. A direct semantic coder can be extraordinarily efficient, particularly on a small command vocabulary.

Consequently, **SpeechCommands alone cannot establish the communication advantage**. A few protected label bits may dominate everything.

The decisive experiment must use open-vocabulary speech and compare against:

- Direct compressed transcript plus neural speech synthesis.
- Transcript or phoneme side information combined with a neural codec.
- Equal-bit FEC and unequal error protection.
- Standard neural codec at a higher source rate.
- Generic intelligibility enhancement.
- ASR-aware codec training without competitor-specific production.

Each method should be evaluated on the same intelligibility, speaker preservation, prosody, and naturalness requirements.

If direct transcript-assisted coding dominates that joint frontier, the communication claim fails.

## 3.4 Cheapest falsification probe

### Stage A — Is the cognitive mechanism present?

Use SpeechCommands initially as a controlled diagnostic dataset.

1. Extract frozen speech-encoder features and codec tokens.
2. Identify real utterances with competing recognition hypotheses under packet erasure.
3. Generate small, rate-preserving RVQ substitutions around relevant phonetic regions.
4. Select competitor-targeted alternatives using one frozen recognizer.
5. Evaluate with different frozen recognizers and human listeners.

Include generic enhancement and random matched-distance token substitutions.

### Stage B — Does it survive realistic source coding?

Move immediately to LibriSpeech, using real utterances and naturally occurring lexical ambiguities.

Measure whether the learned modifications:

- Transfer across speakers.
- Transfer across recognizers.
- Reduce human misunderstandings.
- Preserve voice and prosodic information.
- Survive transcript-assisted direct coding at equal total bits.

**Kill criterion:** Stop if the improvement is confined to the optimization recognizer, disappears under human listening, reduces to generic enhancement, or loses to direct transcript-assisted coding across the relevant quality frontier.

## 3.5 Ideal evaluation

| Item | Specification |
|---|---|
| Diagnostic dataset | SpeechCommands |
| Principal dataset | LibriSpeech |
| Independent statistical unit | Speaker |
| Primary metric | Human lexical confusion probability or listener log loss |
| Contrastive metric | Competitor-specific intervention interaction |
| Semantic metrics | Content-word error, meaning-changing substitution rate, command execution error |
| Preservation metrics | Speaker similarity, prosodic contour, human naturalness |
| Robustness metrics | Cross-recognizer transfer and clean-channel degradation |
| Channel | Packet erasures or simple latent noise at matched transmitted rate |

Use proper probabilistic scores alongside word decisions. A global confidence rescaling control is mandatory.

## 3.6 AI/source-side scope check

The technical research would involve:

- Frozen neural speech representations.
- Listener-model ensembles.
- Generative acoustic alternatives.
- Contrastive latent editing.
- Channel-conditioned neural codec encoding.

This is the direction most closely aligned with generative speech modeling, although it carries the highest risk of losing to direct semantic transmission.

**Three-minute thesis:** Humans change their pronunciation when misunderstanding is likely. Can a neural speech codec learn to do the same while preserving the speaker's voice?

---

# Cross-proposal comparison

| Criterion | 1. Retrospective identity | 2. Missing masker | 3. Hyperarticulation |
|---|---|---|---|
| Scientific mechanism | Query-dependent retrospective inference | History-dependent perception | Competitor-dependent production |
| Channel adaptation | Delay and deadline | Erasure and finite feedback | Noise or erasure statistics |
| Main AI contribution | Compressed trajectory evidence | Receiver-conditioned latent selection | Pragmatic generative speech editing |
| Strongest cheap baseline | Quantized differences plus soft association | Forward protection plus PLC | Protected transcript plus synthesis |
| Most informative falsifier | Reveal private query to camera | Hold target waveform fixed | Swap linguistic competitors |
| Initial experimental cost | Low | Low to moderate, requires listeners | Low initially, moderate for validation |
| Risk of direct coding domination | Medium | Medium | High |
| Potential for 1–2 years | High | High if perceptual effect survives | High if human transfer survives |

# Recommended Round-2 decision

I would advance **Proposal 1 and Proposal 2** into immediate falsification experiments. Proposal 3 deserves a smaller preliminary probe.

The reason is that the first two identify information that ordinary representation design can systematically overlook.

- **Retrospective identity binding** introduces uncertainty about how later observations should change earlier decisions when the receiver possesses private semantic information.
- **The missing masker problem** introduces uncertainty about the distortion function itself because packet delivery changes the listener's perceptual history.
- **Hyperarticulation** introduces freedom to change the source realization while preserving intended meaning, but direct linguistic coding is an unusually formidable competitor.

The most valuable shared methodological principle is to **establish the proposed source-side phenomenon before introducing communication complexity**.

For identity binding, establish a representation advantage at equal bits without packet loss. For masking, establish a human preference reversal with an identical target waveform. For pragmatic speech, establish a competitor-specific interaction that transfers to independent listeners.

Only then introduce FEC, feedback, channel uncertainty, and deadlines. This ordering makes each direction inexpensive to reject and gives any surviving result a substantially stronger scientific foundation.