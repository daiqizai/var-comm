# Round 13 — Panel D
## Three real-system L1+L2 semantic communication proposals

The three proposals investigate different sources of semantic communication gain.

| Proposal | Modality | Core mechanism | Decisive scientific variable | Primary ground truth |
|---|---|---|---|---|
| **D1. Communicating Identity Through Occlusion** | Streaming video | Joint temporal association coding | Dependence between successive identity assignments | Annotated tracking identities |
| **D2. Asking for the Right Speech Fragment** | Speech-to-action | Receiver-directed acoustic refinement | Expected command correction versus expected transcription correction | Intent and entity annotations |
| **D3. Conserving Polarization Under Packet Loss** | Scientific telemetry | Multiple-description waveform coding with physical constraints | When the decoder enforces the transmitted covariance | Recorded waveforms and manually annotated seismic arrivals |

**All numerical improvements below are prospective, falsifiable research targets.** The packet budgets and channel probabilities are calculated quantities. No experimental performance is presented as an observed result.

---

# Common experimental contract

I use the following operational definitions throughout.

- **L1** controls representation, quantization, packetization, redundancy and transmission scheduling.
- **L2** controls how received information interacts with the receiver's causal knowledge, uncertainty and task constraints.
- **Causality** requires that every transmitted symbol depend only on source observations already acquired and feedback already received. Every decision must be committed by its deadline. Ground truth is available exclusively to training and offline evaluation.

### Channel and accounting

Use a stationary two-state Gilbert–Elliott erasure channel with deterministic erasure in the bad state. Given stationary loss probability \(p\) and mean loss-burst length \(B\) in packets,

\[
P(G\rightarrow B)=\frac{p}{B(1-p)},\qquad
P(B\rightarrow G)=\frac1B.
\]

Generate 32 independent channel traces per experimental unit and replay the identical packet-indexed traces across competing methods. The channel model is an experimental impairment applied to real data and real pipelines.

| Resource | D1 Video | D2 Speech | D3 Telemetry |
|---|---:|---:|---:|
| Source update | 50 ms | 40 ms | 500 ms |
| Forward packets/update | 6 × 40 B | 1 × 64 B | 4 × 20 B |
| Reverse packets/update | None | 1 × 8 B | None |
| Total steady-state rate | 38.4 kbps | 14.4 kbps | 1.28 kbps |
| Decision deadline | 150 ms | 145 ms after endpoint | 1,000 ms after block closure |
| Forward \(p,B\) | 0.15, 12 | 0.20, 3 | 0.20, 2 |
| Reverse \(p,B\) | — | 0.05, 2 | — |

Each forward packet includes a four-byte application header covering sequence, packet index or mode, and integrity checking. Reverse packet overhead is included in its eight bytes. Rates are measured at the application datagram boundary. Lower-layer overhead must use identical encapsulation across methods.

### Compute matching

Use fixed hardware, batch size one, fixed precision and synchronized execution. The following are design ceilings to be tested on hardware.

| Proposal | Encoder ceiling/update | Decoder ceiling/update | Matched intervention computation |
|---|---:|---:|---|
| D1 | 50 GMAC, 25 ms | 2 GMAC, 20 ms | 36 joint association hypotheses |
| D2 | 80 MMAC, 8 ms | 400 MMAC, 12 ms | Eight candidate repairs, both scoring heads |
| D3 | 50 MMAC, 20 ms | 200 MMAC, 50 ms | Four reconstruction iterations and four matrix projections |

For the decisive interventions, execute both alternatives and select the experimental branch with a mask. This locks the computational graph, candidate count and operation count. Measure actual MACs, CPU cycles, memory, energy and deadline violations. Classical competitors may spend the entire same resource envelope.

---

# D1. Communicating Identity Through Occlusion

**Modality — Streaming video and embodied temporal perception**

## 1. Three-minute scientific question

Two visually similar people cross paths. A wireless camera loses several consecutive frames. After communication resumes, the receiver detects both people accurately but assigns their identities incorrectly.

A camera-side tracker can communicate its preferred identities. The difficulty is that its preferred assignment can itself be uncertain, particularly when several crossings occur close together.

**Can communicating the dependence between successive identity assignments preserve object permanence better than communicating independently protected boxes, identities or association probabilities?**

The central hypothesis is that temporal identity uncertainty contains information that disappears when a tracker reduces its internal state to individual assignment confidences.

### L1 mechanism

Run a fixed YOLOX detector followed by a causal multi-hypothesis tracker. Use Murty's algorithm to enumerate competing assignments across two consecutive temporal intervals.

For frame \(t\), construct assignment hypotheses connecting

\[
t-4\longrightarrow t-2\longrightarrow t.
\]

Retain six hypotheses for each interval, represented by the preferred assignment and five alternative pairwise exchanges within a persistent 16-slot tracking register.

Transmit a quantized joint association table

\[
Q_{ij}=P(A_{t-4:t-2}=i,\ A_{t-2:t}=j\mid X_{\leq t}).
\]

This table is a compressed description of uncertainty extracted from actual detections and trajectories. The underlying tracker operates over continuous boxes, motion estimates, appearance features and variable object counts.

### L2 causal contract

The receiver maintains its own tracking history and evaluates the 36 assignment paths against its available motion and detection evidence.

It may use observations arriving before the 150 ms deadline. Committed identities remain immutable after that deadline. Missing intermediate detections are marginalized or motion-predicted. No ground-truth tracks, future video or uncharged synchronization messages are available.

Use conditional association likelihoods to avoid counting the same detection evidence twice.

---

## 2. Quantitative phenomenon and prediction

### Exact transmission budget

Each 50 ms frame contains four systematic source packets and two parity packets using a systematic GF(256) RS(6,4) code.

| Field | Bytes/frame |
|---|---:|
| 16 detection records, four 10-bit coordinates and 8-bit confidence each | 96 |
| Active-slot mask | 2 |
| Ten alternative exchanges, two 4-bit slot indices each | 10 |
| \(6\times6\) joint association weights, 8 bits each | 36 |
| **Source payload** | **144** |
| Two parity payloads | 72 |
| Six packet headers | 24 |
| **Total** | **240** |

\[
240\times8\times20=\boxed{38,400\text{ bits/s}}.
\]

All methods must report overflow above 16 simultaneous detections. Excess detections are handled by a fixed, causal priority rule and remain in the evaluation denominator.

Pace the six transmissions uniformly over 50 ms following encoding. Permit classical methods to interleave across frames within the same 150 ms deadline.

### Quantitative phenomenon

Under the specified burst channel, enumerating the six-packet loss patterns gives

\[
P(\text{more than two erasures})=15.82\%.
\]

The probability of losing all six packets is approximately **9.71%**. Consequently, even a strong within-frame MDS code leaves substantial temporal reconstruction work.

Define a crossing-recovery event using ground-truth tracks solely during evaluation. Two previously visible objects overlap or exchange horizontal ordering, a burst removes at least two frames, and both objects subsequently reappear.

### Falsifiable prediction

Against the strongest rate-matched competitor, predict the following on held-out video.

| Metric | Required improvement |
|---|---:|
| TrackEval association accuracy, AssA | ≥ 2.0 percentage points |
| IDF1 | ≥ 1.5 points |
| Identity switches per 1,000 visible object-frames | ≥ 15% reduction |
| Correct identity recovery after crossing bursts | ≥ 6 points |
| Detection accuracy, DetA | Degradation ≤ 0.5 points |

Also report HOTA, recovery time, track fragmentation and identity-posterior calibration.

The predicted effect should increase with crossing ambiguity and burst duration. It should become small for isolated, well-separated objects.

---

## 3. Two competing explanations

**H1 — Temporal dependence carries independent semantic information.**

Two consecutive association decisions can individually appear uncertain while their joint distribution strongly identifies the correct complete trajectory. The receiver benefits from preserving this dependence.

**H2 — Ordinary tracking confidence and redundancy explain the gain.**

The improvement comes from receiving more association information, better calibration, stronger motion smoothing or additional protection of tracking metadata.

---

## 4. Decisive discriminating intervention

### Destroy temporal dependence while preserving both marginals

From the same decoded \(Q\), construct

\[
Q^{\mathrm{ind}}_{ij}
=
\left(\sum_j Q_{ij}\right)
\left(\sum_i Q_{ij}\right).
\]

Compare the full joint table with its independent counterpart.

Both arms receive literally identical packet bytes, detections, quantized probabilities, erasure masks and motion histories. Both calculate all 36 scores and both probability tables.

Only the dependence between the two temporal assignments changes.

For stronger diagnosis, sweep

\[
Q_\alpha=(1-\alpha)Q^{\mathrm{ind}}+\alpha Q,
\quad
\alpha\in\{0,.25,.5,.75,1\}.
\]

H1 predicts a positive dependence-response relationship, concentrated in ambiguous crossings. Measure conditional mutual information and report how often the joint table contains enough dependence for this intervention to be informative.

---

## 5. Killer classical baselines and kill criterion

1. H.264 low-delay video with rate control, systematic RS parity and causal tracking.
2. Delta-coded detection boxes, arithmetic-coded persistent IDs and RS parity.
3. Sender-side complete tracking followed by direct transmission of protected track IDs and motion vectors.
4. Shared-state Kalman prediction with innovation coding and periodic absolute resets.
5. Sliding-window GF(256) coding and diagonal packet interleaving.
6. Independently encoded top-\(k\) association probabilities with optimized unequal protection.
7. Receiver-side multi-hypothesis tracking, JPDA, OC-SORT and coordinate-based TWiX association.
8. Logistic compatibility gating, temperature-scaled scores, causal Gaussian smoothing and graph MBO diffusion with one-to-one assignment projection.

The [DanceTrack evaluation implementation](https://github.com/DanceTrack/DanceTrack) and [TWiX implementation](https://github.com/Guepardow/TWiX/) provide practical starting points.

**Kill the proposal if** any of the following occurs.

- A classical competitor comes within 0.5 AssA points of the full proposal.
- Removing joint dependence costs less than 1.0 AssA point or fewer than 3 points of crossing recovery.
- The gain disappears after matching DetA or accounting for register overflow.
- The joint table is effectively independent across most relevant events.

---

## 6. Ideal public dataset

### [DanceTrack — Official benchmark](https://dancetrack.github.io/)

| Property | Specification |
|---|---|
| Modality | Real multi-person dance video |
| Scale | 100 videos, approximately 105,000 frames and 877,000 boxes |
| Split | 40 training, 25 validation, 35 test videos |
| Temporal rate | 20 fps |
| License | CC BY 4.0 annotations, dataset restricted to non-commercial research |
| Independent statistical unit | Video sequence, grouping clips from the same underlying source where identifiable |
| Ground truth | Per-frame bounding boxes and persistent human identities |

DanceTrack deliberately emphasizes similar appearances, complicated motion and frequent changes in relative position. Its [official repository](https://github.com/DanceTrack/DanceTrack) provides MOT-format annotations and TrackEval integration.

Use an internal training split for tuning, the 25 publicly annotated validation videos for paired inference, and the hidden test benchmark for final confirmation.

**Why D1 is scientifically interesting:** It tests whether temporal correlation itself is a communication resource after individual association probabilities have already been delivered.

---

# D2. Asking for the Right Speech Fragment

**Modality — Streaming speech-to-action under asymmetric packet loss**

## 1. Three-minute scientific question

Consider two damaged spoken commands.

- “Turn **off** the kitchen lights.”
- “Could you please turn off the kitchen lights?”

Recovering the missing action word in the first command may completely change the correct action. Recovering several polite expressions in the second command may substantially improve transcription accuracy without changing the action.

A conventional retransmission policy prioritizes missing acoustic information. An ASR-aware policy prioritizes words with uncertain recognition.

**Can a receiver request the acoustic fragment whose recovery is expected to correct the executable command, even when another fragment would improve transcription more?**

### L1 mechanism

A microphone device maintains a 320 ms circular buffer of eight acoustic chunks.

Each 40 ms transmission carries a low-rate Opus base stream and one independently decodable acoustic refinement. The refinement is produced by a small causal neural encoder with vector quantization.

The receiver sends an eight-byte feedback packet requesting which buffered fragment should receive the next refinement opportunity.

### L2 mechanism

Use a streaming Conformer-CTC recognizer and an incremental intent-and-slot decoder.

For each candidate fragment \(j\), estimate

\[
V_j =
\mathbb E\left[
\ell_{\mathrm{action}}(\hat y,Y)
-
\ell_{\mathrm{action}}(\hat y^{+j},Y)
\mid H_t
\right].
\]

Here \(H_t\) contains only the already received speech, loss history and current recognition state.

Train the value estimator through counterfactual repair replay on training utterances. At inference it predicts the expected benefit of receiving a refinement without observing the missing source audio.

The receiver requests the largest deadline-adjusted expected benefit.

### Causal contract

The receiver cannot inspect the sender's buffer, true utterance, future transcript, forced alignments or final command labels.

The sender responds only after receiving a valid feedback message. Lost feedback triggers a deterministic causal fallback. Repairs arriving after the execution deadline are discarded.

---

## 2. Quantitative phenomenon and prediction

### Exact transmission budget

| Forward packet field | Bytes |
|---|---:|
| Packet header | 4 |
| Constant-budget Opus base | 40 |
| Repair target index | 1 |
| Independently decodable refinement | 15 |
| **Forward total** | **64** |
| **Reverse control packet including overhead** | **8** |

\[
R_f=\frac{64\times8}{0.040}=12,800\text{ bps},
\]

\[
R_r=\frac{8\times8}{0.040}=1,600\text{ bps}.
\]

\[
\boxed{R_{\mathrm{total}}=14,400\text{ bps}}.
\]

For an utterance of duration \(T\), allow two additional charged repair opportunities:

\[
B(T)=576\left(\left\lceil T/0.04\right\rceil+2\right)
\text{ bits}.
\]

Baselines receive the same terminal transmission opportunities.

### Timing

Relative to chunk closure:

- Encoder completes by 8 ms.
- Forward delivery completes by 12 ms.
- Receiver inference completes by 24 ms.
- Feedback reaches the sender by 29 ms.
- The requested refinement can depart in the next transmission at 48 ms.

Two terminal opportunities and the partial-chunk allowance yield a hard endpoint deadline of 145 ms. Include codec lookahead and endpoint detection inside the measured budget, using the [Opus encoder delay controls](https://opus-codec.org/docs/opus_api-1.5/group__opus__encoderctls.html).

Use an explicit push-to-talk endpoint signal charged within the existing header for the main experiment. Evaluate causal voice activity detection separately.

### Quantitative phenomenon

Given the forward channel's mean burst length of three packets, the probability that the forward channel immediately recovers following an erasure is \(1/3\).

With independent reverse-link loss,

\[
P(\text{immediate request and successful response}\mid
\text{current loss})
=
0.95\times\frac13
=
31.67\%.
\]

This makes feedback timing and the selection of older fragments experimentally important.

### Falsifiable prediction

| Metric | Required improvement against strongest baseline |
|---|---:|
| Exact command match, intent plus all typed slot values | ≥ 3.0 percentage points |
| SLU-F1 | ≥ 2.0 points |
| Incorrect action execution rate | ≥ 20% relative reduction |
| Exact entity-value F1 | ≥ 2.5 points |
| Deadline violations | ≤ 0.1% |

Report WER and entity WER independently. A particularly informative result would be superior command accuracy with statistically equivalent WER.

Score a missed deadline as an unsuccessful command. Report abstention and wrong-execution rates separately to prevent selective abstention from creating an artificial advantage.

---

## 3. Two competing explanations

**H1 — Expected action correction is a distinct communication objective.**

The acoustic fragment most valuable to the downstream command parser can differ from the fragment most valuable to ASR. A learned receiver can identify this difference before receiving the repair.

**H2 — Generic uncertainty prioritization is sufficient.**

Any benefit follows from requesting high-entropy words, recent losses, acoustically difficult segments or fragments near the endpoint. Standard confidence calibration and selective-repeat retransmission should match it.

---

## 4. Decisive discriminating intervention

### Change only the target of counterfactual repair valuation

Train two equally sized output heads on the same shared receiver representation using the same counterfactual training replays.

\[
V_j^{\mathrm{command}}
=
\mathbb E[\Delta\text{ command correctness}\mid H_t],
\]

\[
V_j^{\mathrm{ASR}}
=
\mathbb E[\Delta\text{ transcript edit accuracy}\mid H_t].
\]

Execute both heads for all eight candidate chunks on every update. Select the requested fragment using exactly one head.

Everything except the valuation objective is fixed, including feedback timing, candidate ages, available repair opportunities, neural architecture, packet sizes and channel traces.

For the cleanest causal comparison, use a common base-stream-only state for request scoring. Maintain the repair-enhanced state for final action prediction. This prevents previous repair choices from changing the candidate set.

A secondary experiment permits fully adaptive feedback and measures the accumulated policy effect.

**H1 prediction:** The command-valued policy wins primarily on trials where the two heads disagree, particularly around actions, negations, quantities, locations and named entities.

Use annotated spans exclusively for retrospective stratification.

---

## 5. Killer classical baselines and kill criterion

1. Maximum-budget Opus with intrinsic packet-loss concealment and in-band FEC.
2. Opus with systematic GF(256) block parity and matched-delay interleaving.
3. Sliding-window systematic erasure coding with optimized redundancy allocation.
4. ACK/NACK selective repeat with burst-aware delayed retransmission.
5. Energy-, entropy-, recency- and CTC-confidence-based repairs.
6. Quantized acoustic features with predictive arithmetic coding.
7. Direct transmission of compressed incremental ASR tokens, N-best hypotheses and protected intent-slot predictions generated at the sender.
8. Logistic repair compatibility gating, temperature-scaled ASR posteriors, Gaussian temporal smoothing and MBO diffusion on the ASR confusion network.
9. A feedback-free alternative spending the entire combined 14.4 kbps in the forward direction.

The direct semantic transmission baseline is especially important. If sender-side command extraction already solves the task within the measured compute budget, receiver-directed repair has a much weaker deployment case.

**Kill the proposal if** any of the following occurs.

- Command-valued repair improves exact command match by less than 1.5 points over the ASR-valued intervention.
- The best classical or direct semantic competitor comes within 1.0 point.
- The apparent benefit disappears after controlling for repair age, loss length and successful repair count.
- The mechanism requires future token alignment or violates its deadline.

---

## 6. Ideal public dataset

### [SLURP — Official repository](https://github.com/pswietojanski/slurp)

[Official acoustic archive](https://zenodo.org/records/4274930) · [Original benchmark paper](https://aclanthology.org/2020.emnlp-main.588/)

| Property | Specification |
|---|---|
| Modality | Real spoken assistant commands |
| Scale | 72,277 real recordings, approximately 58 hours, 177 speakers |
| Semantic diversity | 18 domains with annotated intents, actions and entity values |
| License | Text CC BY 4.0, audio CC BY-NC 4.0 |
| Independent statistical unit | Unique command prompt identified by `slurp_id`, with speaker-cluster sensitivity analysis where identifiers are available |
| Ground truth | Human-authored transcripts, scenario, action, entity types and lexical fillers |

The [dataset license](https://github.com/pswietojanski/slurp/blob/master/LICENSE.txt) distinguishes textual and acoustic material.

Use exclusively real recordings for held-out evaluation. Group all recordings of the same prompt during statistical analysis. Evaluate headset and distant-microphone recordings separately because the original paper documents that the channels are not sample-synchronized.

The released annotations provide intended commands. Misread prompts remain a possible label-noise source, so report a secondary analysis using the released recording-quality metadata without feeding it to the communication system.

**Why D2 is scientifically interesting:** It makes the downstream value of information an experimentally manipulable variable using a real interactive communication channel.

---

# D3. Conserving Polarization Under Packet Loss

**Modality — Multichannel scientific seismic telemetry**

## 1. Three-minute scientific question

A seismic station continuously measures ground motion along three axes. A waveform reconstruction can achieve low squared error while distorting the relative orientation and correlation of those axes.

Those distortions can change the polarization structure used to identify seismic arrivals.

A conventional scientific codec compresses the waveform, protects it with parity and interpolates missing samples. An alternative is to communicate a compact measurement of the block's actual multichannel structure alongside several independently useful waveform descriptions.

**Can enforcing measured three-component covariance throughout reconstruction recover more accurate seismic timing than equally protected waveform coding followed by an identical final covariance correction?**

This tests a physical constraint that can be measured directly from the source.

### L1 mechanism

For each 500 ms block at 100 Hz, let

\[
X\in\mathbb R^{3\times50}
\]

contain the three measured signal components after a fixed causal preprocessing filter.

Compute the uncentered second-moment matrix

\[
G=XX^\top.
\]

Its trace measures block signal energy in the recorded units. Its eigenvectors and eigenvalues describe polarization and directional concentration.

Encode \(G\) using a quantized lower-triangular factor and log-energy scale. Transmit the same compact statistic in four independently useful waveform descriptions.

A causal temporal convolutional encoder produces four complementary quantized latent groups. Train using randomly erased subsets of these groups.

### L2 mechanism

The decoder predicts a waveform from the received descriptions and recent reconstruction history.

Given the decoded positive semidefinite matrix

\[
\tilde G=LL^\top,
\]

apply the projection

\[
\mathcal P_{\tilde G}(Z)
=
\arg\min_Y\|Y-Z\|_F^2
\quad\text{subject to}\quad
YY^\top=\tilde G.
\]

For a compact SVD

\[
L^\top Z=U\Sigma V^\top,
\]

the projection is

\[
\mathcal P_{\tilde G}(Z)=LUV^\top.
\]

Use four iterations alternating learned temporal reconstruction with this physically constrained projection.

The encoded statistic directly limits the admissible reconstructed waveforms. The neural decoder still has to infer sample ordering, phase and arrival timing.

### Causal contract

The sender computes the statistic only after the corresponding 500 ms block closes. The receiver uses received descriptions and causal preceding blocks.

If all four descriptions disappear, the receiver performs ordinary causal concealment and declares that the source constraint was unavailable. Such blocks remain in the aggregate results.

No arrival labels, event locations, source magnitudes or future windows enter the codec.

---

## 2. Quantitative phenomenon and prediction

### Exact transmission budget

| Field per packet | Bytes |
|---|---:|
| Header and integrity information | 4 |
| Quantized log energy | 2 |
| Six quantized normalized triangular-factor entries | 6 |
| Complementary waveform latent | 8 |
| **Total** | **20** |

Normalize the reconstructed factor to the decoded energy scale. Reserve an energy code for all-zero blocks.

Four packets per block give

\[
4\times20\times8=640\text{ bits/block},
\]

\[
\boxed{R=1,280\text{ bits/s}}.
\]

Relative to three 100 Hz channels represented at 16 bits/sample,

\[
R_{\mathrm{reference}}=4,800\text{ bits/s}.
\]

The proposed rate represents a 3.75-fold reduction against that reference, including the transmitted redundancy.

Send packets at 25, 150, 275 and 400 ms after block closure. The 1,000 ms decision deadline allows classical alternatives to exploit additional block interleaving.

### Quantitative phenomenon

At \(p=0.2\), \(B=2\), exact four-packet pattern enumeration gives

| Reception event | Probability |
|---|---:|
| At least one description received | 97.50% |
| Only one description received | 6.25% |
| Exactly two descriptions received | 13.59% |
| All descriptions lost | 2.50% |

An RS(4,2) code loses complete recoverability on 8.75% of blocks. The proposed design retains the measured second moment whenever a single description arrives, with correspondingly fewer bits available for detailed waveform reconstruction.

This is a measurable rate-allocation tradeoff.

### Falsifiable prediction

Evaluate recovered signals using a frozen causal phase picker trained independently on clean waveforms. Add a classical STA/LTA detector as a second evaluator.

| Metric | Required improvement |
|---|---:|
| P-wave detection F1 within ±100 ms | ≥ 2.5 percentage points |
| S-wave detection F1 within ±200 ms | ≥ 3.0 points |
| Median absolute arrival-time error | ≥ 15% reduction |
| Median principal polarization-axis error | ≥ 20% reduction |
| False detections per noise hour | No more than 5% relative increase |
| Waveform normalized RMSE | No more than 5% relative degradation |

Report eigenvalue errors, waveform correlation and frequency-band energy error, including all erasure patterns.

For principal-axis evaluation, use sign-invariant angle and report results separately for well-separated and nearly degenerate eigenvalues.

The key scientific outcome is improved arrival timing. Reproducing a transmitted covariance by construction is a compliance check.

---

## 3. Two competing explanations

**H1 — Physical constraints interact productively with temporal inference.**

Enforcing the measured covariance during reconstruction restricts intermediate waveform hypotheses and improves phase and arrival-time recovery, even after final covariance error is matched.

**H2 — Repeated energy metadata and final rescaling explain everything.**

The receiver benefits from knowing the energy and directional statistics. Applying one classical projection after ordinary reconstruction should provide essentially the same operational performance.

---

## 4. Decisive discriminating intervention

### Move the physical constraint inside or outside iterative inference

Let \(F_k\) be the \(k\)-th temporal reconstruction update.

**Arm A — Constraint inside the reconstruction loop**

\[
Z_{k+1}=\mathcal P_{\tilde G}(F_k(Z_k)).
\]

**Arm B — Constraint applied only to the final result**

\[
Z_{k+1}=F_k(Z_k),\qquad
\hat X=\mathcal P_{\tilde G}(Z_4).
\]

Both branches calculate four reconstruction updates and four projections. In Arm B, intermediate projection results are computed and discarded.

Use the same frozen weights, initial latent reconstruction, received bytes, quantized physical statistic and channel trace. During training, randomly alternate the two projection schedules to avoid a model trained exclusively for one schedule.

Both final reconstructions satisfy the same decoded covariance constraint. Verify numerically that their constraint residuals are equivalent.

Any remaining advantage in independently assessed arrival timing is therefore evidence for an interaction between constraint enforcement and temporal inference.

Include separately retrained versions of both architectures as a robustness check.

---

## 5. Killer classical baselines and kill criterion

1. Differential integer coding, zlib and STEIM-style predictive coding with bit-depth adaptation and systematic GF(256) parity.
2. Wavelet transform coding with embedded bit allocation, arithmetic coding and RS protection.
3. Multichannel Karhunen–Loève transform coding with shared-state prediction.
4. Classical multiple-description vector quantization and redundant frame coding.
5. Sliding-window erasure codes with matched-delay block interleaving.
6. Covariance metadata plus waveform compression followed by the identical final SVD projection.
7. Kalman concealment, causal Gaussian interpolation, logistic reliability gating and temperature calibration.
8. Graph MBO diffusion using temporal and cross-component affinities followed by physical projection.
9. Direct transmission of locally estimated phase picks and uncertainty, alongside the best remaining waveform representation under the same rate budget.

For the last competitor, measure both scientific extraction performance and waveform utility. Also report its unrestricted phase-picking performance as a separate task-only baseline.

**Kill the proposal if** any of the following occurs.

- Final-only projection comes within 1.0 F1 point of iterative enforcement for both phase types.
- The best classical waveform competitor matches performance within 1.0 F1 point while satisfying the waveform-quality constraint.
- Improvements disappear on a second independently trained picker or classical detector.
- Improved phase recall is explained by an unacceptable increase in noise-triggered detections.
- The only substantial improvement is the directly transmitted covariance statistic.

---

## 6. Ideal public dataset

### [INSTANCE — Official INGV seismic benchmark](https://www.pi.ingv.it/banche-dati/instance/)

[Dataset DOI](https://doi.org/10.13127/instance) · [Original scientific publication](https://essd.copernicus.org/articles/13/5509/2021/)

| Property | Specification |
|---|---|
| Modality | Real three-component seismic sensor streams |
| Events | 54,008 earthquakes |
| Event waveforms | 1,159,249 |
| Noise waveforms | 132,330 |
| Acquisition | 120-second records sampled at 100 Hz |
| License | CC BY 4.0 |
| Independent statistical unit | Earthquake event, grouping all associated stations |
| Ground truth | Recorded waveforms and analyst-reviewed P/S arrival samples |

The [dataset publication](https://essd.copernicus.org/articles/13/5509/2021/) documents the manual phase annotations, recording preparation and waveform selection process.

Use chronological, event-disjoint training, validation and testing. Add a station-disjoint external-generalization test and group noise results by station-day.

**Critical leakage control.** INSTANCE records commonly contain approximately 15–20 seconds of pre-P-arrival data. Randomize causal replay starting positions, suppress absolute record position as an input and include genuine noise recordings. Otherwise a decoder could learn the dataset's window construction.

Use the recorded digital-count waveforms for the principal experiment. The conserved quantity is blockwise signal second moment in the supplied units. This avoids claiming conservation of total earthquake energy, which these station measurements cannot establish.

**Why D3 is scientifically interesting:** It distinguishes transmitting a physical statistic from using that statistic to change the trajectory of scientific reconstruction.

---

# Cross-proposal statistical acceptance protocol

All three proposals should face the same evidentiary standard.

### 1. Baseline optimization

Tune each baseline independently on development data, including its compression rate, parity fraction, interleaving depth, calibration and smoothing parameters.

Allow redundancy allocation over the entire feasible range. Include repetition, systematic MDS coding and unequal error protection. Select configurations before inspecting held-out outcomes.

### 2. Test more than one operating point

| Condition | Loss probability | Mean burst variation | Rate |
|---|---:|---:|---:|
| Clean control | 0% | — | \(1.0R\) |
| Mild | 5% | Half nominal | \(1.0R\) |
| Nominal | As specified | Nominal | \(1.0R\) |
| Severe | 30% | Twice nominal | \(1.0R\) |
| Rate sensitivity | Nominal | Nominal | \(0.75R,\ 1.25R\) |

Include IID-loss controls at equal average loss rates and additional empirical packet-loss traces where available.

### 3. Independent inference

Average repeated channel outcomes within each real experimental unit before performing statistical tests.

- **D1:** Video-level paired differences.
- **D2:** Command-prompt-level paired differences, accounting for repeated recordings.
- **D3:** Earthquake-level paired differences, accounting for multiple stations.

Use 10,000 paired cluster-bootstrap resamples and report 95% confidence intervals. Apply Holm correction across the three primary claims. For DanceTrack, supplement bootstrap inference with paired video-level permutation tests because the public validation set contains only 25 sequences.

A proposal survives only when its primary effect reaches the preregistered practical threshold, its corrected confidence interval excludes zero, and its discriminating intervention supports the stated mechanism. Underpowered results remain inconclusive.

---

# Panel D recommendation

| Criterion | D1 Video | D2 Speech | D3 Telemetry |
|---|---|---|---|
| Mechanistic originality | High | Very high | Very high |
| Causal identification | Excellent | Very good | Excellent |
| Ground-truth objectivity | Excellent | Very good | Excellent |
| Public benchmark scale | Moderate | High | Very high |
| Implementation difficulty | High | Medium–high | Medium–high |
| Risk of classical baseline dominance | High | High | Medium–high |
| Recommended priority | 3 | 2 | **1** |

**I would advance D3 first.** Its strongest feature is the ability to deliver identical packets, identical measured physical information, identical final constraint satisfaction and matched computation while changing only when that information influences reconstruction. The large population of real events also supports unusually strong statistical testing.

**D2 is the strongest interactive semantic communication candidate.** Its central claim can survive even if conventional speech recognition accuracy remains unchanged.

**D1 is the highest-risk temporal perception candidate.** Direct protected track-ID transmission is a formidable competitor. A positive result after the marginal-preserving intervention would provide especially compelling evidence that temporal dependence has independent communication value.

The three proposals collectively isolate three distinct potential resources for semantic communication — **joint temporal dependence, task-conditioned feedback, and physically constrained inference**. None requires a synthetic finite-state task to establish its scientific claim.