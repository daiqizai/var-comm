# Cycle 6 · Round 23 — Panelist A
## Layer 1 · Sender-Side Counterexamples & Dogma Refutation

All three proposals are prospective, falsifiable hypotheses. The numerical thresholds below are preregistered screening criteria, not experimental results.

| Proposal | Dogma under attack | Predicted inversion |
|---|---|---|
| A1 | Temporally consistent compression improves correspondence | Deliberately inconsistent compression grids improve motion recovery |
| A2 | Removing more acoustic interference improves intelligibility | Restoring discarded interference recovers more correct words |
| A3 | Locally optimal geometric representatives preserve scene structure | Higher-distortion point representatives produce fewer fictitious surfaces |

---

## A1. The Stationary Artifact Trap — Break Temporal Consistency to Recover Motion

### 1. Widely held dogma & 3-minute scientific question

**Dogma.** A sender should maintain consistent spatial partitioning across consecutive frames to minimize temporal compression artifacts.

**Question.** Can intentionally shifting the compression grid between frames improve a frozen optical-flow estimator, even when the aggregate single-frame reconstruction quality is exactly identical?

### 2. Concrete counterintuitive anomaly

Construct two JPEG reconstructions of each frame using different horizontal origins of the \(8\times8\) transform grid.

- \(A\) uses the original grid.
- \(B\) uses a four-pixel horizontal offset, implemented through padding and cropping.

For consecutive frames, compare:

| Sender policy | Evaluated reconstruction pairs |
|---|---|
| Consistent grid | \(AA,\ BB\) |
| Inconsistent grid | \(AB,\ BA\) |

Every reconstructed frame appears exactly once under each policy. Consequently, their aggregate PSNR, LPIPS, encoded payload and individual-frame artifact distributions are identical.

**Prediction.** At aggressive compression, inconsistent grids reduce optical-flow endpoint error by at least 5% on pixels whose true horizontal motion lies near \(4\bmod 8\) pixels. The advantage reverses near \(0\bmod 8\).

The strongest discovery would be a periodic relationship between true displacement and the preferred compression-grid offset.

### 3. Competing explanations

- **H1 — Structural correspondence interference.** Repeated block boundaries generate stationary features that compete with genuine moving features inside the frozen correspondence network. The network becomes attracted to displacements aligning artificial boundaries.
- **H2 — Ordinary reconstruction-quality variation.** Different grid origins preserve different image details, and apparent motion improvements arise from better individual reconstructions or boundary padding.

### 4. Decisive single-variable intervention

Change only the **cross-frame relationship between grid origins**.

Use the complete four-pair crossover above, identical JPEG quantization tables, 4:4:4 sampling, identical padding dimensions and a common padded transmission budget. Exclude a 32-pixel image border from evaluation.

Predefine two motion strata, restricting vertical displacement to within one pixel of a multiple of eight.

\[
S_0=\{p:\operatorname{dist}(u_p,8\mathbb Z)<1\}
\]

\[
S_4=\{p:\operatorname{dist}(u_p,8\mathbb Z+4)<1\}
\]

H1 predicts opposite treatment effects in these strata. H2 has difficulty explaining this phase-dependent crossover because the individual reconstructions are reused exactly.

### 5. Cheapest fail-fast falsifier

**Budget — ≤15 A800 GPU-minutes.**

- **Frozen model:** Torchvision `raft_small`, `Raft_Small_Weights.DEFAULT`, evaluation mode.
- **Dataset:** KITTI 2015 optical-flow training set, first 32 labeled image pairs.
- **Codec:** JPEG quality 8 and 15.
- **Workload:** 256 frozen forward evaluations with 12 flow updates each. Batch where memory permits.

**Kill rule.** Terminate if any of the following holds:

1. Inconsistent grids improve \(S_4\) endpoint error by less than 5% at both qualities.
2. The predicted treatment-effect reversal between \(S_0\) and \(S_4\) is absent at both qualities.
3. The effect is concentrated in fewer than one-third of eligible image pairs.

Stop at the compute ceiling and classify an undersized run as inconclusive.

### 6. Ideal dataset, independent unit & executable metric

- **Dataset:** Full KITTI 2015 training set, followed by MPI Sintel as a secondary domain.
- **Independent unit:** Driving sequence, with image pairs nested within sequence.
- **Primary metric:** Ground-truth flow endpoint error.
- **Secondary metric:** KITTI Fl-all and displacement-dependent signed horizontal flow bias.
- **Mechanistic evidence:** Excess predicted motion concentrated around grid-aligned displacement classes.

The receiver must recover a dense motion field for previously unseen frames. Grid metadata alone cannot supply that field.

### 7. Deadliest classical baseline & honest failure prediction

**Baseline.** Equal-payload WebP, motion-compensated video coding, JPEG with decoder-side deblocking, and a compression-aware classical correspondence estimator. Include direct dense-flow transmission using quantized flow and entropy coding.

**Likely failure.** Modern deblocking or motion-compensated coding may eliminate most stationary artifact attraction. Direct flow transmission may dominate for a receiver requesting exclusively motion.

**Scientific survival criterion.** A reproducible displacement-dependent crossover remains valuable as a counterexample to temporal-consistency dogma. A communication-performance claim additionally requires competitive results against the classical codecs.

---

## A2. The Beneficial Recontamination Paradox — Return the Noise That Contains Missing Words

### 1. Widely held dogma & 3-minute scientific question

**Dogma.** A speech sender should remove as much interference as possible before spending scarce bits on waveform transmission.

**Question.** Can deliberately restoring part of a neural denoiser's discarded residual worsen measured acoustic fidelity while improving the factual accuracy of the decoded transcript?

### 2. Concrete counterintuitive anomaly

For noisy speech \(x=s+n\), apply a frozen neural enhancer \(D\):

\[
y=D(x),\qquad r=x-y.
\]

Construct sender outputs

\[
z_\alpha=y+\alpha r,\qquad
\alpha\in\{0,0.15,0.30,0.50,1\}.
\]

Encode every output using identical Opus constant-bitrate settings.

**Prediction.** An intermediate residual restoration level produces a minimum in word error rate, even where post-codec SI-SDR decreases relative to fully enhanced speech.

The recovered words should disproportionately involve low-energy consonants, short function words and utterance-final syllables.

The proposed anomaly is a **nonmonotonic relationship between enhancement strength and transmitted linguistic correctness**.

### 3. Competing explanations

- **H1 — Structured phonetic erasure.** The enhancer systematically removes weak speech components sharing spectral characteristics with interference. Restoring their correctly timed residuals repairs missing phonetic evidence.
- **H2 — Generic acoustic regularization.** Residual addition merely changes loudness, suppresses conspicuous enhancement artifacts or moves the waveform closer to the recognizer's preferred noise distribution. Residual linguistic content is incidental.

### 4. Decisive single-variable intervention

At fixed residual strength \(\alpha=0.30\), manipulate only the **temporal alignment of the discarded residual**.

| Treatment | Transmitted waveform |
|---|---|
| Fully enhanced | \(y\) |
| Aligned restoration | \(y+0.30r\) |
| Misaligned restoration | \(y+0.30\,\operatorname{Shift}_{500\mathrm{ms}}(r)\) |

Use a circular shift for long utterances, exclude wraparound regions in the mechanistic analysis, and normalize integrated output loudness identically. Match residual energy, source utterance, enhancement inference, encoder settings, packet count and recognition compute.

Compute both residual variants in every arm and select the transmitted waveform afterward.

H1 predicts that correctly aligned restoration should outperform both controls. H2 predicts a substantial benefit from misaligned residuals as well.

The shift preserves the residual's global spectrum and energy. It does change its local temporal envelope, so a positive result warrants a subsequent envelope-matched control.

### 5. Cheapest fail-fast falsifier

**Budget — ≤15 A800 GPU-minutes.**

- **Frozen enhancer:** `speechbrain/metricgan-plus-voicebank`.
- **Frozen recognizer:** `openai/whisper-tiny.en`, deterministic greedy decoding.
- **Speech:** LibriSpeech `test-other`, first 96 eligible utterances of 3–12 seconds, distributed across speakers.
- **Noise:** Real MUSAN noise recordings mixed at 5 dB input SNR using fixed offsets.
- **Transport:** libopus, mono, 16 kHz input, 16 kbps hard CBR, 20 ms packets, DTX disabled.

Evaluate the three intervention arms and the unenhanced Opus control. The clean reference is available exclusively for evaluation.

**Kill rule.** Abandon the proposal unless aligned restoration simultaneously achieves:

1. At least 5% relative WER improvement over fully enhanced transmission.
2. At least 3% relative WER improvement over misaligned restoration.
3. At least 0.3 dB lower mean post-codec SI-SDR than fully enhanced transmission.
4. Fewer word deletions than fully enhanced transmission.

Record the result as inconclusive if the budget expires before a balanced speaker sample is processed.

### 6. Ideal dataset, independent unit & executable metric

- **Primary benchmark:** LibriSpeech `test-other` with held-out MUSAN and DEMAND noise recordings.
- **Real-recording validation:** CHiME-4 real noisy evaluation speech.
- **Independent unit:** Speaker, with noise-recording identity treated as a crossed source of variation.
- **Primary metric:** Reference-transcript WER using fixed normalization.
- **Secondary metrics:** Word deletion rate, phoneme-conditioned recognition errors, named-entity accuracy where annotated and independent-recognizer transfer.
- **Fidelity witness:** Post-codec SI-SDR on paired-reference data.

For the full study, require waveform delivery supporting transcription, speaker verification and time-localized word queries selected after transmission.

### 7. Deadliest classical baseline & honest failure prediction

**Baseline.** Direct noisy-speech Opus, Wiener filtering plus Opus, conventional spectral subtraction, strength-tuned neural enhancement, and transcript transmission with timestamps and speaker information.

**Likely failure.** A conventional partial Wiener filter may preserve weak consonants sufficiently well to match the proposed residual restoration. Direct transcript coding should dominate when transcription is the sole receiver objective.

The meaningful communication setting requires reusable speech access across unknown downstream requests. A 300-bit answer cannot reconstruct arbitrary long-form speech, speaker characteristics and time-localized acoustic evidence.

---

## A3. The Centroid Hallucination Paradox — Better Geometry Creates Nonexistent Surfaces

### 1. Widely held dogma & 3-minute scientific question

**Dogma.** When transmitting one representative per occupied voxel, the centroid is the natural optimal choice because it minimizes local squared reconstruction error.

**Question.** Can replacing optimal centroids with less accurate observed points reduce false obstacles and improve reconstruction of independently observed surfaces?

### 2. Concrete counterintuitive anomaly

Partition a real LiDAR scan into occupied voxels. For voxel \(V\) containing points \(P_V\), define:

\[
c_V=\frac{1}{|P_V|}\sum_{p\in P_V}p
\]

and

\[
m_V=\underset{p\in P_V}{\arg\min}\ \|p-c_V\|_2.
\]

The first representative is the centroid. The second is the observed point nearest the centroid.

The centroid satisfies the exact identity

\[
\sum_{p\in P_V}\|p-m_V\|^2
=
\sum_{p\in P_V}\|p-c_V\|^2+
|P_V|\|m_V-c_V\|^2.
\]

Thus the observed representative necessarily incurs equal or greater within-voxel squared distortion before quantization.

**Prediction.** At voxel widths of 0.4–0.8 m, observed representatives increase within-voxel distortion while reducing independently verified free-space violations by at least 15%, especially around vehicle boundaries, poles and partially occluded structures.

A centroid between two physical surfaces can describe a location occupied by empty space.

### 3. Competing explanations

- **H1 — Mixed-surface hallucination.** Squared-error minimization averages incompatible physical surfaces into fictitious geometry. Observed representatives preserve surface membership.
- **H2 — Evaluation or visibility artifact.** Apparent improvements arise from producing fewer visible projections, different point density, moving objects, pose error or near-range sampling bias.

### 4. Decisive single-variable intervention

Change only the **representative selection rule within geometrically ambiguous voxels**.

Classify candidate voxels using source-only geometry, requiring at least six points and two separated local clusters under a preregistered distance criterion.

- **Control:** Transmit the centroid in every voxel.
- **Treatment:** Replace the centroid with the nearest observed representative only in candidate voxels.

Both senders compute both candidates. They transmit identical voxel occupancies and one fixed-width three-dimensional offset per occupied voxel.

Use eight bits per coordinate within each voxel. Round the centroid to its nearest representable lattice point, ensuring it retains minimum squared distortion among all representable offsets.

The receiver requires no indicator describing which representative rule was used.

Evaluate both reconstructions against exactly the same held-out rays, reporting common-coverage results and full-coverage results separately.

**Mechanistic prediction.** The benefit should concentrate in mixed-surface voxels and largely disappear when applying an equal number of replacements to geometrically homogeneous voxels.

### 5. Cheapest fail-fast falsifier

**Budget — ≤15 CPU-minutes.**

- **Dataset:** KITTI Odometry sequence `00`, first 40 nonoverlapping scan pairs separated by five frames.
- **Public reference:** Provided ground-truth poses and Velodyne scans.
- **Implementation:** NumPy, SciPy `cKDTree`, vectorized spherical projection.
- **Voxel sizes:** 0.4 m and 0.8 m.
- **Receiver:** Deterministic geometric reprojection into the held-out scan.

This proposal uses the real high-dimensional benchmark branch of the mandate, with no pretrained model required.

A reconstructed point constitutes a candidate free-space violation when it lies substantially in front of an independently measured surface along a sufficiently close held-out ray.

Use a 0.5 m depth margin, a narrow angular matching tolerance, static-region filtering where available and identical visibility rules.

**Kill rule.** Reject if:

1. Free-space violations decrease by less than 15% at both voxel sizes.
2. Held-out surface recall decreases by more than one percentage point.
3. The improvement disappears under common-ray evaluation.
4. The expected local distortion ordering fails after quantization.

This screening experiment should terminate at the CPU budget even if all scan pairs have not been processed.

### 6. Ideal dataset, independent unit & executable metric

- **Dataset:** SemanticKITTI sequences with pose information, followed by an independent driving dataset with repeated observations.
- **Independent unit:** Driving sequence or nonoverlapping spatial trajectory segment.
- **Primary metric:** Held-out free-space violation rate on static regions.
- **Secondary metrics:** Held-out surface precision and recall, occupied/free/unknown classification, and nearest-surface depth error.
- **Distortion witness:** Quantized within-voxel source-assignment squared error.

The principal geographical test should exclude moving-object regions and report results across range, voxel occupancy and surface discontinuity.

The receiver must support dense geometric queries from previously undisclosed viewpoints, preventing a small pose or obstacle-list message from substituting for the transmitted representation.

### 7. Deadliest classical baseline & honest failure prediction

**Baseline.** Equal-rate MPEG G-PCC geometry coding, entropy-coded octree occupancy, adaptive voxel subdivision, conventional nearest-observed-point sampling and two-representative allocation at discontinuities.

**Likely failure.** Adaptive octree subdivision may dominate both single-representative schemes because it can spend additional bits precisely where multiple surfaces occur. Observed-point sampling may also be familiar to point-cloud practitioners.

The strongest contribution would therefore be a measured reversal between a mathematically guaranteed local distortion ordering and independently verified physical scene correctness, together with the conditions predicting that reversal.

---

## Panelist A — Recommended execution order

| Rank | Proposal | Scientific leverage | Principal risk |
|---|---|---|---|
| **1** | **A1 — Stationary artifact trap** | Exactly matched reconstruction marginals and a distinctive periodic prediction | Modern codecs may suppress the effect |
| **2** | **A3 — Centroid hallucination** | Provable local distortion ordering with independent physical verification | Existing adaptive geometry coding may dominate |
| **3** | **A2 — Beneficial recontamination** | Direct linguistic consequences of source enhancement | Partial enhancement is an established competing explanation |

**Primary recommendation — A1.** The four-pair crossover removes an unusually large class of rate, quality and source-selection confounders. A displacement-dependent reversal would challenge the assumption that independently measured reconstruction quality and temporal consistency adequately characterize communication utility for frozen correspondence networks.