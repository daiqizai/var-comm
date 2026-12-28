# Panel B — Round 14, Cycle 4 Round 2

## Executive recommendation

| Priority | Proposal | Central scientific question | Main threat | GPU budget |
|---|---|---|---|---:|
| **1** | **B3 — Rotation-product residual telemetry** | Can a few additional bits preserve the ordered physical effect of a quantized gyroscope stream? | First-order geometric correction and direct endpoint coding | 8 min |
| **2** | **B1 — Rank-completed constrained reconstruction** | Does exact intermediate feasibility improve reconstruction beyond equally conditioned final projection? | Separately trained outside-loop decoder | 17 min |
| **3** | **B2 — Counterfactual played-history concealment** | Does immutable playback change the optimal recovery action when authentic evidence is identical? | Classical rollback, overlap-add and proactive redundancy | 18 min |
| | | | **Total planned** | **43 min** |

I would advance B3 first. It has an exact physical derivation, a genuinely different communication mechanism, and encouraging preliminary results on real DEV signals.

### Checks performed during this review

I located the UCI-HAR DEV21 manifest and its actual inertial signal files on PFS. I also verified an available Python environment with PyTorch 2.11.0+cu128, NumPy 2.2.6 and SciPy 1.15.3.

I ran numerical checks on the first four existing DEV folds, comprising 12 participants and 4,249 windows. **No CONFIRM participant data was opened.** I also benchmarked a small CPU speech-generator architecture.

The current execution environment has no accessible GPU driver. All A800 budgets below are prospective, with explicit runtime gates. LibriSpeech audio remains unopened.

---

# B1 — Rank-completed inside-loop versus outside-loop physical constraint projection

## 1. Three-minute question and contract

**Question.** When a receiver knows the quantized second-order physical statistics of a motion window, does enforcing those statistics during every reconstruction iteration recover more of its actual temporal trajectory than enforcing them once at the end?

The central claim concerns the computational usefulness of intermediate feasibility. Both competing decoders receive exactly the same physical information.

### Communication contract

Use UCI-HAR total acceleration and body angular velocity, six channels at 50 Hz. Each independently coded window contains 128 samples.

| Quantity | Fixed contract |
|---|---|
| Window | \(6\times128\), 2.56 s |
| Packets | 8 × 64 bytes |
| Header | 2 bytes per packet |
| Protected physical descriptor | 14 bytes per packet |
| Transform coefficients | 48 bytes per packet |
| Total transmitted | 4,096 bits |
| Rate | **1,600 bit/s** |
| Reconstruction iterations | Three learned updates and one final projection |
| Deadline | 20 ms after window acquisition |
| Decoder limit | 5 million MACs/window plus four specified matrix factorizations |

The descriptor occupies 42 source bytes.

- Six channel means × 12 bits.
- Twenty-one lower-triangular covariance-factor entries × 12 bits.
- Twelve reserved bits.

Encode these 42 bytes using systematic RS(8,3), with 14-byte shards.

The waveform stream occupies 288 source bytes, comprising the first 48 non-DC DCT coefficients of six channels, each quantized to eight bits. Apply systematic RS(8,6), with 48-byte shards.

Implement both erasure codes through precomputed GF(256) multiplication and inversion tables in NumPy. No external Reed–Solomon package is required.

Each systematic waveform shard carries an interleaved selection of frequencies across all channels. Freeze quantizer ranges, companding and channel normalization using training participants only.

The complete wire cost is

\[
8(16+112+384)=4096\text{ bits}.
\]

There are no free masks, descriptors, packet identifiers or channel observations.

The latency allocation is 8 ms packet serialization, 4 ms transport allowance and 8 ms decoder execution. This is block telemetry with a 2.56-second acquisition period.

The [official UCI-HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) documents the sampling frequency, signals, participant split and overlapping windows.

## 2. Exact theorem and prospective predictions

### Rank-completed projection theorem

Let

\[
Z\in\mathbb R^{d\times T},\qquad
G=LL^\top,\qquad
L\in\mathbb R^{d\times r},
\]

where \(L\) has full column rank and \(r\le T\).

Consider

\[
\min_Y\|Y-Z\|_F^2
\quad\text{subject to}\quad YY^\top=G.
\]

Every feasible \(Y\) has the representation

\[
Y=LQ,\qquad QQ^\top=I_r.
\]

Indeed, feasibility implies \(\operatorname{range}(Y)=\operatorname{range}(L)\), and applying \(L^\dagger\) to both sides establishes the row-orthonormality condition.

Writing \(A=L^\top Z\), the objective becomes

\[
\|L\|_F^2+\|Z\|_F^2-2\langle A,Q\rangle.
\]

Suppose \(\operatorname{rank}(A)=k\le r\), with positive-singular-value SVD

\[
A=U_k\Sigma_kV_k^\top.
\]

Complete both orthonormal systems,

\[
\bar U=[U_k,U_0]\in\mathbb R^{r\times r},
\]

\[
\bar V=[V_k,V_0]\in\mathbb R^{T\times r},
\]

where \(U_0,V_0\) contain exactly \(r-k\) orthonormal complement vectors.

Then an exact solution is

\[
\boxed{
Y^\star=L\bar U\bar V^\top.
}
\]

**Proof of feasibility.**

\[
Y^\star Y^{\star\top}
=L\bar U\bar V^\top\bar V\bar U^\top L^\top
=LL^\top.
\]

**Proof of optimality.** Von Neumann's trace inequality gives

\[
\langle A,Q\rangle\le\sum_{i=1}^k\sigma_i(A).
\]

The constructed solution attains equality. Consequently,

\[
\boxed{
D^\star=\|L\|_F^2+\|Z\|_F^2-2\|L^\top Z\|_*.
}
\]

For \(k<r\), the minimizer is generally nonunique. The null-space completion must use a fixed decoder convention independent of the clean target.

If \(r=0\), return zero.

A reduced SVD retaining **all \(r\) singular directions**, including zero singular values, is sufficient when the matrix dimensions permit it. Truncating to the numerical rank is the critical failure.

### Exact centering convention

Let

\[
H=I-\frac1T\mathbf1\mathbf1^\top,
\qquad
B^\top B=I_{T-1},
\qquad
BB^\top=H.
\]

Use the non-DC orthonormal DCT basis for \(B\).

Define the population covariance of the standardized physical signal as

\[
C_X=\frac1T XHX^\top.
\]

Transmit its quantized factor \(\tilde C=LL^\top\), alongside the quantized mean \(\tilde\mu\).

The actual reconstruction operator is

\[
\boxed{
\mathcal P(Z)=
\tilde\mu\mathbf1^\top+
\sqrt T\,\Pi_{LL^\top}
\left(\frac{ZB}{\sqrt T}\right)B^\top.
}
\]

It satisfies

\[
\frac1T\mathcal P(Z)\mathbf1=\tilde\mu,
\]

\[
\frac1T\mathcal P(Z)H\mathcal P(Z)^\top=\tilde C.
\]

Centering therefore requires \(r\le T-1\).

For the operational descriptor, use a regularized Cholesky factor with positive quantized diagonal entries. Maintain separate rank-deficient unit tests of the general theorem.

### Temporal identifiability limitation

For any orthogonal \(O\),

\[
(XO)(XO)^\top=XX^\top.
\]

For centered covariance, additionally require \(O\mathbf1=\mathbf1\).

Consequently, time reversal, admissible temporal permutations and many other transformations preserve the descriptor. The Gram matrix cannot identify temporal order, event timing or phase.

The transform packets provide temporal information. The projection controls how the decoder uses it.

### Preliminary numerical verification

I tested centered six-channel DEV windows using deliberately rank-deficient initial estimates and full-rank target factors.

| Rank of \(L^\top Z\) | Median relative Gram error, truncated solution | Maximum relative Gram error, completed solution |
|---:|---:|---:|
| 0 | 1.000 | \(1.20\times10^{-14}\) |
| 1 | 0.967 | \(1.26\times10^{-15}\) |
| 3 | 0.851 | \(1.18\times10^{-15}\) |
| 6 | \(7.20\times10^{-16}\) | \(1.84\times10^{-15}\) |

These are FP64 numerical feasibility checks on real DEV-derived matrices. They establish the implementation issue independently of any neural reconstruction gain.

## 3. H1 versus H2

**H1 — Intermediate feasibility has decision value.**

Repeated projection prevents physically inconsistent intermediate estimates from directing subsequent updates toward an incorrect temporal trajectory. The benefit should be concentrated in severely erased but descriptor-recoverable windows.

**H2 — Conditioning and terminal feasibility explain the gain.**

An independently trained decoder can represent the requisite physical relationships in its intermediate features. Repeated exact projection either adds negligible information or prematurely fixes ambiguous temporal directions.

There is an important theoretical reason to take H2 seriously. For squared-error reconstruction constrained to a known feasible set \(\mathcal F(E)\),

\[
\hat X^\star(E)
\in\operatorname*{argmin}_{Y\in\mathcal F(E)}
\|Y-\mathbb E[X\mid E]\|_F^2.
\]

This follows by conditional expectation decomposition.

An ideal estimator therefore needs only one terminal projection. Any B1 advantage must arise from finite computation, finite data or optimization.

### Preregistered predictions

1. Relative waveform MSE improvement of at least **3%** against the separately trained outside-loop decoder in the three-to-five-erasure regime.
2. At least **2%** improvement in first-difference MSE.
3. Less than 1% relative degradation when the waveform code is fully recoverable.
4. Performance advantage should shrink when the descriptor is experimentally corrupted or temporal evidence becomes complete.

## 4. Exact discriminating intervention

Use three tied-weight residual iterations in the 127-dimensional non-DC DCT coordinates.

Each iteration receives:

- Current reconstruction.
- Received coefficient values.
- Coefficient availability mask.
- A six-channel spectral feature.
- Six means and 21 descriptor entries, broadcast across frequency.

This gives 51 input channels. Use a \(51\to32\to32\to6\) Conv1d network with kernel width three and same padding.

The shared architecture has **8,614 trainable parameters** and **3,255,264 convolution MACs** across three iterations.

Train the following models independently.

| Arm | Intermediate state | Final operation |
|---|---|---|
| IN | Exact projected state | Exact projection |
| OUT | Unconstrained state with Gram-conditioned spectral features | Exact projection |
| OUT-efficient | Unconstrained state, direct descriptor conditioning | Exact projection |
| SOFT | Continuous spectral shrinkage | Exact projection |

For the primary IN/OUT comparison, calculate the same SVD and matrix multiplications at every iteration. IN uses completed singular weights equal to one. OUT uses a nonfeasible spectral feature with weights

\[
w_i=\frac{\sigma_i}{\sigma_i+\lambda},
\]

while preserving its unconstrained recurrent state.

Both execute the same spectral factorization schedule. OUT performs only one exact feasibility projection, at the end.

Also give OUT-efficient the opportunity to spend saved factorization time on extra tied-weight updates under the same measured deadline.

Freeze a common gradient treatment for the SVD, including a straight-through version tested in both arms. Compare independent training seeds and training losses.

**Critical intervention.** Keep the packet contents, erasure pattern, quantization, network size, optimization steps and compute schedule fixed. Change whether the intermediate state is exactly feasible.

### Exact erasure accounting

For \(e\) erased packets:

| Erasures | Physical descriptor | Waveform packets |
|---:|---|---|
| 0–2 | Fully recoverable | Fully recoverable |
| 3–5 | Fully recoverable | Partial systematic data and remaining parity equations |
| 6–7 | Unrecoverable | Partial |
| 8 | Unavailable | Unavailable |

Use all 256 masks for final DEV evaluation, grouped by erasure count. Separately report contiguous bursts.

For \(e\ge6\), all methods use the same descriptor-missing fallback. Include this outcome in unconditional risk.

Report conditional risk alongside the exact mixture

\[
R(p)=\sum_{m\in\{0,1\}^8}
p^{|m|}(1-p)^{8-|m|}R_m
\]

for \(p=0.1,0.25,0.4\).

Do not claim an operational gain solely from conditionally favorable masks.

## 5. Deadliest baselines and KILL criteria

### Classical

1. KLT across channels, DCT across time, RS and final completed SVD.
2. Quantized first differences with STEIM-inspired integer packing, RS and final completed SVD.
3. Haar wavelet coding, coefficient allocation optimized on training subjects, RS and final completed SVD.
4. Gaussian conditional reconstruction using estimated training covariance, followed by exact projection.
5. Alternating coefficient-consistency and exact physical projection.
6. Descriptor-free codec reallocating all descriptor bits to waveform and erasure protection.

Use fixed packet capacity with charged padding and explicit overflow handling for variable-length integer coding. Include an optimized protection-allocation sweep for the strongest classical codec.

### Modern

- Independently trained OUT and OUT-efficient.
- Mask-conditioned temporal CNN with learned cross-channel mixing.
- Soft spectral regularization with independently selected strength.

### KILL

Reject the core mechanism if any of the following holds.

- IN fails to improve severe-erasure waveform MSE by 3% against the strongest trained outside-loop arm.
- The paired subject-level confidence interval includes zero improvement.
- First-difference recovery worsens by more than 1%.
- A classical equal-rate codec matches IN within 1%.
- The apparent gain exists only under intermediate distribution mismatch.
- Quantized-target feasibility fails beyond the declared numerical tolerance.
- The advantage vanishes under matched measured latency.

**No secondary claim based solely on covariance error is admissible.** All exact-final-projection competitors should already satisfy that metric.

## 6. Benchmark and feasibility

Use the existing UCI-HAR DEV21 manifest and its seven participant folds.

- Folds 0–3 for training.
- Fold 4 for validation.
- Folds 5–6 for the prospective DEV evaluation.
- Preserve all nine CONFIRM participants.

Independent unit is the participant. Every overlapping window, erasure mask and repeated initialization is nested within that participant.

| Operation | GPU-min |
|---|---:|
| Throughput and feasibility checks | 1 |
| IN and OUT, two seeds each | 8 |
| OUT-efficient and SOFT | 4 |
| Mask evaluation and ablations | 3 |
| Timing and numerical checks | 1 |
| **Total** | **17** |

Use batches of 64, initially 1,000 updates per main fit. Benchmark the actual batched \(6\times127\) factorization implementation before committing to the full schedule. Reduce updates identically across competing arms if necessary and declare an optimization-inconclusive result if training has not stabilized.

**Assessment:** Scientifically defensible, with a substantial risk that H2 wins. The theorem is necessary mathematical infrastructure. The research contribution must come from the controlled placement experiment.

---

# B2 — Pure played-history causal isolation under a 20 ms irrevocable deadline

## 1. Three-minute question and contract

**Question.** Suppose two receivers possess exactly the same authentic packet evidence, with exactly the same arrival times, but have already played different plausible concealments. Should their next recovery actions differ?

This experiment separates authentic information recovery from the irreversible consequences of playback.

### Communication contract

Use [LibriSpeech dev-clean](https://www.openslr.org/12/), 16 kHz mono speech, with the 40 speakers divided by speaker identity.

| Quantity | Fixed contract |
|---|---|
| Frame duration | 5 ms |
| Samples per frame | 80 |
| Packet size | 360 bits |
| Rate | **72 kbit/s** |
| Playout deadline | 20 ms from frame start |
| Evidence cutoff | 17 ms |
| Processing allowance | 3 ms |
| Previous evidence | Eight frames |
| Future evidence | At most two frames, subject to arrival |
| Neural decoder ceiling | 500,000 MACs/frame |
| Playback | Irrevocable |

Use independently restartable differential PCM packets.

| Field | Main stream | Proactive redundancy |
|---|---:|---:|
| Sequence number | 16 | 16 |
| Initial sample | 16 | 16 |
| Initial quantizer index | 8 | 8 |
| 79 differential samples | 316 | 237 |
| Delayed redundancy | 0 | 80 |
| Padding | 4 | 3 |
| **Total** | **360** | **360** |

The DRED-style competitor pays for redundancy by reducing differential quantization from four to three bits.

Use closed-loop adaptive differential quantization with fixed published encoder and decoder update rules, implemented with NumPy integer arithmetic.

### Dataset dependency correction

LibriSpeech uses FLAC files, as confirmed by the [reference dataset loader](https://raw.githubusercontent.com/pytorch/audio/main/src/torchaudio/datasets/librispeech.py). Neither `wave` nor `scipy.io.wavfile` reads native FLAC.

The current environment also lacks the `flac` and `ffmpeg` executables.

Therefore, the pure-stack preparation route must include a small standard-library/NumPy FLAC reader following [RFC 9639](https://www.rfc-editor.org/rfc/rfc9639.html). It must support STREAMINFO, frame headers, constant/verbatim/fixed/LPC subframes, Rice residuals, wasted bits, predictor reconstruction and CRC/PCM-MD5 validation.

Decode selected mono utterances into PCM arrays once on CPU. Reject unsupported or incorrectly decoded files explicitly. The official archive is 322.3 MiB, with [published checksums](https://www.openslr.org/resources/12/md5sum.txt).

This preparation path remains to be implemented and verified. It is the principal execution risk for B2.

## 2. Exact decision theorem

Let

- \(E\) contain all authentic observations, availability masks and arrival times at the decision cutoff.
- \(P\) denote immutable past playback.
- \(X\) denote the next clean speech frame.
- \(a\) denote a recovery action.

The fundamental causal experiment generates \(P_+\) and \(P_-\) by randomized interventions independent of \(X\) conditional on \(E\).

Consequently,

\[
X\perp P\mid E.
\]

### Necessary negative result

For an unconstrained decoder with squared clean-waveform loss,

\[
\mathbb E[X\mid E,P]=\mathbb E[X\mid E].
\]

Thus, randomized played history has **zero additional Bayes information about the clean future waveform**.

A proposal claiming otherwise would fail identifiability.

Played history can still have decision value when the receiver's available actions depend on the already emitted signal.

### Positive theorem with an explicit renderer

Let two entirely evidence-derived candidate continuations be \(g_0(E)\) and \(g_1(E)\).

Let \(p(P)\) be a pitch-synchronous extension of the immutable played suffix. Let \(W\) be a fixed diagonal crossfade operator.

The actual rendered output is

\[
y_a(E,P)=(I-W)p(P)+Wg_a(E).
\]

Use pure clean-frame waveform distortion

\[
\ell_a=\|y_a-X\|_2^2.
\]

Define

\[
d=W(g_1-g_0),\qquad
m=\frac12W(g_1+g_0).
\]

Then

\[
\boxed{
\ell_1-\ell_0
=
2\langle d,m+(I-W)p(P)-X\rangle.
}
\]

Taking conditional expectations yields

\[
\Delta(P)=
2\langle d,m+(I-W)p(P)-\mathbb E[X\mid E]\rangle.
\]

Hence,

\[
\Delta(P_+)-\Delta(P_-)
=
2\langle d,(I-W)(p_+-p_-)\rangle.
\]

The optimal choice flips whenever

\[
\boxed{\Delta(P_+)\Delta(P_-)<0.}
\]

For equiprobable branches, the expected excess loss of the best evidence-only action over a played-history-aware action is

\[
\boxed{
V(E)=
\frac{|\Delta_+|+|\Delta_-|-|\Delta_++\Delta_-|}{4}.
}
\]

When actions flip,

\[
V(E)=\frac12\min(|\Delta_+|,|\Delta_-|)>0.
\]

This is an exact finite-action decision result using waveform distortion alone.

When \(W=I\), the effect disappears. That is a mandatory negative control.

The theorem establishes value under a specified playback-dependent action family. It does not establish that a learned dual-history architecture beats a receiver allowed to bypass that renderer.

## 3. H1 versus H2

**H1 — Immutable playback changes the recovery decision.**

Given identical authentic evidence, sufficiently different plausible played histories create different optimal phase alignment, recovery duration or excitation transitions. A learned policy exploits this interaction better than classical resynchronization.

**H2 — A conventional renderer already captures the effect.**

The useful dependence is fully explained by pitch matching, cached-state rollback, crossfade or time-domain alignment. The additional learned history input supplies negligible value once these mechanisms are implemented competently.

### Prospective predictions

- At least 10% of eligible paired events exhibit a clean-waveform oracle action flip.
- Played-history conditioning recovers at least 25% of the measured finite-action oracle gap.
- At least 3% lower clean recovery MSE than the separately trained evidence-only policy.
- At least 2% lower spectral distortion.
- No worsening of boundary error or full-stream clean distortion.
- The played-history advantage contracts toward zero under unrestricted hard reset.

## 4. Exact discriminating intervention

### Fixed evidence experiment

Let the next decision frame be \(j\), beginning at time zero.

Use the following immutable packet trace.

| Packet | Arrival relative to \(j\) | Status |
|---|---:|---|
| \(j-3\) | Never | Erased |
| \(j-2\) | Never | Erased |
| \(j-1\) | +15.5 ms | Authentic late packet |
| \(j\) | Never | Erased |
| \(j+1\) | +11.5 ms | Available |
| \(j+2\) | +16.5 ms | Available |

Frame \(j-1\) was irrevocably committed at +15 ms. The authentic packet arrives after that commitment and before frame \(j\)'s +17 ms evidence cutoff.

Construct two execution branches from the same pre-burst snapshot.

- \(P_+\) uses slightly advanced causal pitch repetition across the concealed interval.
- \(P_-\) uses slightly delayed causal pitch repetition.

Use matched RMS envelopes and continuous initial joins. Generate both from the already available past, using no clean future samples. Freeze intervention strength on training speakers.

For each paired event:

1. Serialize all authentic packets and their timestamps once.
2. Replay the identical serialized evidence into both branches.
3. Reconstruct the evidence cache independently from the authentic trace.
4. Change only the emitted concealment PCM and the playback-derived state.
5. Verify byte-identical evidence tensors and evidence-cache states before the next decision.
6. Evaluate both policies against the same clean future.

Do not pass the branch label, intervention random seed, clean samples or oracle loss to the model.

The primary estimand averages both interventions for every eligible event. Report naturally generated concealment histories separately as an external-validity check.

### Learned policy

Use a small buffered generator and selector.

- Evidence input is 11 frames × 81 values, including one availability indicator per frame.
- Generator architecture is \(891\to128\to128\to160\), producing two 80-sample candidates.
- Selector architecture is \(1131\to64\to2\), receiving evidence, candidates and played suffix.
- Evidence-only selector receives an evidence-derived proxy suffix of identical dimensionality.

The generator and selector jointly require:

\[
150,912+72,512
=
\boxed{223,424\text{ MACs/frame}}.
\]

Total parameters are 223,906.

Train the evidence-only and dual-history selectors independently against rendered clean-frame losses. Keep the candidate generator fixed during the principal policy comparison.

Also train an unrestricted small generator that can directly generate the next frame without compulsory overlap-add.

### Measured implementation timing

I benchmarked these exact dense-layer dimensions under PyTorch 2.11, using one Intel Xeon Platinum 8350C CPU thread, eager inference, batch size one, 256 warmups and 10,000 timed calls.

| Component | Median | p99 | Maximum |
|---|---:|---:|---:|
| Buffered generator | 46.6 µs | 50.8 µs | 276 µs |
| Generator, selector and crossfade | 91.5 µs | 114.3 µs | 3,375 µs |

One combined call exceeded 3 ms.

These measurements use initialized networks and fixed input tensors. They exclude packet parsing, cache rebuilding and feature extraction. The actual experiment must time those operations too, count every overrun and execute a precomputed causal fallback when the output cannot be committed on time.

### Separate distortion endpoints

Use four independently reported metrics.

**A. Clean waveform recovery**

\[
D_{\mathrm{wav}}=
\frac{\sum_{t\in R}(\hat x_t-x_t)^2}
{\sum_{t\in R}x_t^2+\epsilon}.
\]

Here \(R\) contains only newly committed samples. Previously emitted audio is excluded.

**B. Spectral recovery**

Compute log-magnitude STFT error using 64-, 128- and 256-sample windows supported entirely within the newly emitted 20 ms recovery interval. Also report the 64-sample result for the first recovery frame.

**C. Boundary error**

Report the discontinuity in first differences relative to clean speech at the recovery join.

**D. Interior recovery**

Recompute clean waveform error after excluding the first 2 ms, followed by a stricter exclusion of the first 5 ms.

The headline endpoint is waveform recovery. Boundary error is a separate guardrail. A weighted composite cannot rescue a failed waveform result.

## 5. Deadliest baselines and KILL criteria

### Classical

1. Adaptive pitch repetition with energy decay.
2. Cached LPC synthesis-state rollback using authentic late packets.
3. Rollback followed by normalized cross-correlation phase search and overlap-add.
4. Partial rollback with interpolation between authentic and played synthesis states.
5. Evidence-only reconstruction with an explicitly optimized classical playback-dependent renderer.
6. Unrestricted hard reset and buffered interpolation.

Prior speech work already addresses [late-packet decoder state recovery and smooth voiced transitions](https://www.isca-archive.org/interspeech_2006/anderson06_interspeech.pdf). The distinguishing contribution must be the fixed-evidence counterfactual experiment and any demonstrated benefit beyond these techniques.

### Proactive redundancy

Implement a competitive DRED-style rate allocation.

The 80 additional bits in packet \(t\) describe previous speech features, using ten eight-bit vector-quantized indices for a causal trailing 20 ms representation. Train codebooks on training speakers, using pitch, LPC-derived spectral envelopes, band energies and excitation descriptors.

Compare at least two redundancy offsets, including immediate preceding-frame recovery. Decode redundancy only when its containing packet actually arrived before the applicable evidence cutoff.

The [Opus DRED design](https://opus-codec.org/demo/opus-1.5/) establishes the importance of transmitting compact descriptions of preceding speech. This proposed pure-stack implementation is a DRED-style competitor, with no claim of bitstream compatibility or equivalence to production Opus.

### Modern

- Independently trained evidence-only selector.
- Unrestricted buffered generator with matched width and deadline.
- Played-history-aware generator using direct waveform output.
- Generator with trained evidence-state rollback and classical phase alignment.

### KILL

Reject the learned dual-history claim if:

- Evidence bytes, timestamps or reconstructed evidence caches differ across the causal pair.
- The effect disappears after introducing cached rollback and classical phase alignment.
- Oracle action flips occur in fewer than 10% of eligible events.
- Improvement is confined to the boundary metric.
- The 2 ms interior waveform result fails to improve.
- An unrestricted evidence-only generator matches the dual-history system under both waveform and boundary constraints.
- Equal-rate forward redundancy wins full-stream distortion without a compensating recovery advantage.
- Deadline fallbacks erase the claimed gain.

A result showing zero extra information about clean speech and positive constrained action value would still be theoretically coherent. A result showing only a forced-crossfade artifact would terminate the proposal.

## 6. Benchmark and feasibility

Use a fixed speaker-disjoint split of LibriSpeech dev-clean.

| Partition | Speakers | Maximum speech per speaker |
|---|---:|---:|
| Training | 24 | 120 s |
| Validation | 4 | 120 s |
| Evaluation | 12 | 120 s |

Select complete utterances deterministically by speaker and utterance ID before inspecting audio quality.

Independent unit is the speaker. Use 200 eligible paired events per evaluation speaker where available, averaging over interventions and traces within speaker.

| Operation | GPU-min |
|---|---:|
| Profiling and generator training | 5 |
| Independent selectors | 4 |
| Unrestricted generator and rollback model | 4 |
| Learned redundancy decoder | 2 |
| Counterfactual evaluation | 2 |
| Deadline replay | 1 |
| **Total** | **18** |

Audio decoding, packet generation, LPC, pitch estimation and vector-quantizer fitting occur on CPU before GPU allocation.

Start with 2,000 generator steps and 1,000 steps per smaller model, using batches of 256. Enforce the total runtime cap.

**Assessment:** Strongest causal formulation of the three proposals. Highest danger of a legitimate null result, especially against the classical renderer and full-rate buffered generator.

---

# B3 — Ordered rotation-product residuals for erasure-resilient gyroscope telemetry

## 1. Three-minute question and contract

**Question.** Can a compressed gyroscope packet preserve the physical rotation produced by its samples, even when independently quantized angular velocities accumulate substantial orientation error?

The mechanism communicates the discrepancy between two **ordered products of rotations**. It requires neither covariance matching nor played-history reconstruction.

This addresses a real problem in low-rate inertial telemetry. A downstream system may care more about the integrated orientation increment than the samplewise squared error of angular velocity.

### Basic mechanism

For eight gyroscope samples, transmit:

1. Coarsely quantized three-axis angular velocities.
2. A fine correction describing the discrepancy between their integrated rotation and the source rotation.
3. A backup absolute rotation increment for the preceding packet.

The decoder distributes the correction throughout the packet by a minimum-energy rotation bridge.

### Exact communication contract

| Field | Bits |
|---|---:|
| Sequence identifier | 16 |
| Eight samples × three axes × six bits | 144 |
| Current rotation residual, three × ten bits | 30 |
| Previous absolute rotation increment, three × fourteen bits | 42 |
| **Total per packet** | **232** |

Gyroscope sampling frequency is 50 Hz. Each packet covers 160 ms.

Base quantization step is 0.25 rad/s, with signed indices \([-32,31]\).

Residual quantization step is \(8\times10^{-5}\) rad.

Backup absolute rotation-vector quantization step is \(4\times10^{-4}\) rad, covering the principal logarithm range.

For independently coded 128-sample windows, transmit 16 packets and a 64-bit terminal backup packet.

\[
16(232)+64=3776\text{ bits}.
\]

\[
\boxed{R=1475\text{ bit/s}.}
\]

Charge the initial unused backup field and terminal padding.

### Compute and latency

- Packet acquisition is 160 ms.
- Immediate reconstruction is allowed 5 ms after packet reception.
- Single-erasure recovery may wait for exactly one subsequent packet.
- Maximum reconstruction delay from the beginning of an erased packet is 325 ms.
- Classical decoder uses at most 24 rotation products, 12 rotation exponentials and 12 logarithms per packet, plus scalar quantization operations.
- Learned competitors receive a ceiling of 250,000 MACs/packet and the same deadline.

Use explicit batched Rodrigues formulas in PyTorch or `scipy.spatial.transform.Rotation` on CPU.

## 2. Exact physical derivation

Let

\[
u_i=\Delta t\,\omega_i,\qquad
\Delta t=0.02\text{ s}.
\]

Define the original cumulative rotation

\[
A_i=\prod_{j=1}^i\operatorname{Exp}(u_j^\wedge)
\]

and the coarse quantized cumulative rotation

\[
B_i=\prod_{j=1}^i\operatorname{Exp}(v_j^\wedge),
\]

where \(v_i=\Delta t\,Q(\omega_i)\).

For a packet of \(n=8\) samples, the encoder calculates

\[
r=\operatorname{Log}(A_nB_n^{-1})^\vee.
\]

Transmit its quantized version

\[
q=Q_h(r).
\]

The receiver constructs

\[
\boxed{
Y_i=\operatorname{Exp}\left(\frac{i}{n}q^\wedge\right)B_i.
}
\]

Recover angular velocities through

\[
\hat\omega_i=
\frac1{\Delta t}
\operatorname{Log}(Y_{i-1}^{-1}Y_i)^\vee.
\]

This correction respects the order of the original increments.

### Theorem 1 — Endpoint error bound

For the standard geodesic distance on \(SO(3)\),

\[
d(A_n,Y_n)
=
d(\operatorname{Exp}(r^\wedge),\operatorname{Exp}(q^\wedge)).
\]

The exponential mapping satisfies

\[
d(\operatorname{Exp}(r^\wedge),\operatorname{Exp}(q^\wedge))
\le\|r-q\|_2.
\]

This follows by evaluating the length of the exponential image of the straight line joining the rotation vectors. The relevant rotational Jacobian has operator norm at most one.

Provided no residual component saturates,

\[
\boxed{
d(A_n,Y_n)\le\frac{\sqrt3}{2}h.
}
\]

With the proposed residual step,

\[
d(A_n,Y_n)\le69.282\ \mu\mathrm{rad}.
\]

This bound is independent of the base waveform quantization error, subject to representability of the residual.

There is also a useful range guarantee. If none of the base samples clips,

\[
d(A_n,B_n)
\le
8\sqrt3\frac{0.25(0.02)}2
=0.034641\text{ rad}.
\]

The ten-bit residual range covers this bound. Base clipping must be counted separately.

### Theorem 2 — Minimum-energy distribution of the correction

Consider all corrected paths satisfying

\[
Y_0=B_0=I,\qquad
Y_n=\operatorname{Exp}(q^\wedge)B_n.
\]

Minimize distortion of the individual rotational increments,

\[
J(Y)=
\sum_{i=1}^n
d^2(Y_{i-1}^{-1}Y_i,\ B_{i-1}^{-1}B_i).
\]

Define the correction trajectory

\[
D_i=Y_iB_i^{-1}.
\]

Bi-invariance of the rotational distance gives

\[
J(Y)=\sum_{i=1}^n d^2(D_{i-1},D_i).
\]

Triangle inequality and Cauchy–Schwarz imply

\[
J(Y)
\ge
\frac1n
\left(\sum_i d(D_{i-1},D_i)\right)^2
\ge
\frac{\|q\|_2^2}{n}
\]

for the principal correction vector.

Equality is attained by the constant-speed geodesic

\[
D_i=\operatorname{Exp}\left(\frac inq^\wedge\right).
\]

Therefore,

\[
\boxed{
Y_i=\operatorname{Exp}\left(\frac inq^\wedge\right)B_i
}
\]

is the minimum-energy correction relative to the base sequence.

The theorem concerns the rotational change introduced by correction. It gives no guarantee of minimum angular-velocity error against the unknown source waveform.

### Why summed angular velocity is insufficient

The Baker–Campbell–Hausdorff expansion gives

\[
\operatorname{Log}
\left(\prod_i\operatorname{Exp}(u_i^\wedge)\right)^\vee
=
\sum_i u_i+
\frac12\sum_{i<j}u_i\times u_j+
O(\|u\|^3).
\]

The cross-products encode temporal ordering.

For multi-axis human motion, an additive correction of the integrated angular velocities generally leaves residual rotation error.

Ordinary SO(3) preintegration is established in inertial estimation, including [work using rotational preintegration losses](https://onlinelibrary.wiley.com/doi/full/10.1002/rob.70082). The proposed contribution is the finite-bit residual communication mechanism, its geometric distribution at the decoder and its erasure-recovery behavior. Worldwide novelty would require further literature review.

## 3. H1 versus H2

**H1 — Communicating the exact ordered-product residual creates a useful rate-distortion advantage.**

For the same side-bit budget and substantially identical sample fidelity, the receiver can preserve integrated rotation more accurately than additive correction, first-order geometric correction or a conventional predictive codec.

**H2 — Simpler sufficient statistics already explain the improvement.**

A transported first-order residual, improved bit allocation, direct endpoint coding or a standard predictive quantizer achieves the same practical orientation accuracy.

### Preliminary real-signal experiment

I ran the basic correction mechanism on **1,952 dynamic UCI-HAR DEV windows**, representing 31,232 eight-sample gyroscope packets from the 12 training participants.

The source reference was the ordered integration of the original gyroscope samples. No external orientation ground truth was assumed.

All corrections used the same three ten-bit residual components.

| Reconstruction | Median endpoint error | p95 endpoint error | Gyro RMSE |
|---|---:|---:|---:|
| Six-bit base only | 6,540 µrad | 11,711 µrad | 0.07216 rad/s |
| Additive integral correction | 137.9 µrad | 397.4 µrad | 0.06718 rad/s |
| Transported first-order correction | 40.6 µrad | 61.5 µrad | 0.06718 rad/s |
| **Exact rotation-product correction** | **39.3 µrad** | **55.0 µrad** | **0.06718 rad/s** |

The largest observed endpoint error for exact correction was **67.68 µrad**, below the theoretical 69.28 µrad bound.

The simple additive method is substantially weaker. The transported first-order baseline is much more competitive, with only approximately 10.6% higher p95 error relative to its own p95.

These are exploratory CPU measurements without erasures or participant-level inference. The endpoint-backup stream has not yet been evaluated.

### Prospective predictions

1. At least 5% lower participant-level p95 endpoint error than transported first-order correction.
2. At least fourfold lower p95 endpoint error than additive correction.
3. Less than 0.5% increase in angular-velocity RMSE relative to the strongest correction baseline.
4. Zero violations of the theoretical endpoint bound on unsaturated, received packets, allowing declared floating-point tolerance.
5. Stronger geometric advantage in packets with large multi-axis ordering effects.

## 4. Exact discriminating intervention

### Intervention A — Same base packets, different residual statistics

Freeze the transmitted six-bit base samples and side-bit count.

Compare the following 30-bit residuals.

**Additive**

\[
r_{\mathrm{sum}}=\sum_i(u_i-v_i).
\]

**Transported first order**

\[
r_{\mathrm{first}}=
\sum_i
B_{i-1}
\operatorname{Log}
\left(
\operatorname{Exp}(u_i^\wedge)
\operatorname{Exp}(-v_i^\wedge)
\right)^\vee.
\]

**Exact ordered product**

\[
r_{\mathrm{exact}}=
\operatorname{Log}(A_nB_n^{-1})^\vee.
\]

Include a second-order Baker–Campbell–Hausdorff residual as another aggressive classical competitor.

All geometric residual variants use the same quantization grid and correction bridge.

This isolates the value of retaining higher-order composition information.

### Intervention B — Same exact residual, different correction trajectory

Compare:

- Entire correction applied at the final sample.
- Uniform additive rate adjustment.
- Minimum-energy geometric bridge.
- Learned temporal distribution of the exact residual.

Every method receives the same exact endpoint information.

This separates the coding contribution from the waveform-distribution contribution.

### Intervention C — Isolated erasures

When packet \(i\) disappears, use the 42-bit backup carried by packet \(i+1\).

Decode its absolute rotation-vector increment. Construct a base trajectory using causal angular-rate extrapolation or interpolation with the newly received packet, followed by a rotation bridge satisfying the recovered endpoint.

The backup has geodesic error bounded by

\[
\frac{\sqrt3}{2}(4\times10^{-4})
=
346.41\ \mu\mathrm{rad}
\]

in the absence of clipping.

A lost packet's internal waveform remains uncertain. Report endpoint and internal trajectory fidelity separately.

Use identical masks across codecs:

- Independent packet erasure at 5%, 10% and 20%.
- Every possible isolated erased packet.
- Two- and three-packet contiguous bursts.
- Terminal backup erasure.

During a burst, an earlier erased packet whose backup also disappeared receives no fabricated endpoint guarantee.

### Intervention D — Natural motion dependence

Measure the noncommutativity proxy

\[
\kappa=
\left\|
\operatorname{Log}(A_n)^\vee-\sum_i u_i
\right\|_2.
\]

Freeze low-, middle- and high-\(\kappa\) thresholds on training participants.

Evaluate whether the exact-product advantage increases with \(\kappa\). This is a secondary mechanism test. The primary outcome includes every eligible dynamic packet.

## 5. Deadliest baselines and KILL criteria

### Classical

1. KLT and adaptive DPCM with 216 payload bits.
2. Error-feedback scalar quantization.
3. Additive integrated-rate correction.
4. Transported first-order and second-order corrections.
5. Direct endpoint coding with optimized division between waveform, current endpoint and backup.
6. Absolute orientation checkpoints plus interpolation.
7. Differential integer packing and systematic erasure protection.
8. Packet-local rotational error feedback.
9. Nested high- and low-resolution endpoint descriptions distributed across consecutive packets.

The direct endpoint codec is particularly dangerous. It can transmit the physical statistic itself and use the remaining bits for waveform details.

Permit each classical competitor to optimize its allocation over integer field sizes under the exact 232-bit total and the same recovery deadline. Include differential quantization of endpoint vectors.

### Modern

- Small temporal autoencoder with a differentiable SO(3) preintegration loss.
- Learned residual quantizer with a 30-bit bottleneck.
- Quantized gyro predictor with learned endpoint correction and identical backup capacity.

A useful architecture is a three-layer, width-32 temporal convolutional encoder and decoder with straight-through scalar quantization. Keep all neural competitors below the declared operation ceiling.

### Primary evaluation endpoints

Report the participant-averaged statistics for:

\[
D_{\mathrm{end}}=
d(A_n,\hat A_n),
\]

\[
D_{\mathrm{path}}=
\frac1n\sum_i d^2(A_i,\hat A_i),
\]

\[
D_\omega=
\frac1{3n}\sum_i\|\omega_i-\hat\omega_i\|_2^2.
\]

Also report cumulative 128-sample orientation drift, clipping rate, high-frequency waveform error and deadline failures.

### KILL

Reject the mechanism if:

- Any unsaturated exact-product packet violates the proven endpoint bound beyond numerical tolerance.
- The p95 improvement against transported first-order correction is below 5%.
- A second-order correction matches the exact method within 2% at lower computational cost.
- Direct endpoint coding achieves equal or better operational distortion at equal rate and latency.
- The endpoint advantage causes more than 0.5% angular-rate RMSE regression.
- The result appears only after excluding difficult dynamics or clipped packets.
- Operational erasure risk is dominated by the backup allocation and the proposed residual mechanism adds negligible independent value.

A particularly important failure would be an elegant bound that improves endpoint precision far beyond the accuracy useful for downstream motion analysis. Include a fixed clean-trained activity classifier and assess whether reconstructed rotational trajectories preserve activity decisions. Keep that result secondary to physical reconstruction.

## 6. Benchmark and feasibility

Use the existing UCI-HAR DEV21 split, with precisely the same participant separation as B1.

The source is the measured three-axis gyroscope signal in rad/s. The rotation reference is its numerical integration under a fixed convention. UCI-HAR has no external high-precision orientation reference, so this experiment evaluates communication-induced integration error, without claims about absolute inertial navigation accuracy.

| Operation | GPU-min |
|---|---:|
| Classical geometric implementation and tests | 0 |
| Learned quantizer training | 3 |
| Neural baseline training | 3 |
| Erasure replay and timing | 1 |
| Paired ablations | 1 |
| **Total** | **8** |

The core method, theorem verification and classical comparisons can run entirely on CPU. The GPU budget is principally for eliminating modern learned alternatives.

**Assessment:** Best immediate candidate. The preliminary geometry result is real, the rate ledger closes, and a strong first-order baseline has already materially reduced the apparent advantage. The remaining scientific question is whether the exact residual survives joint rate allocation and erasure protection.

---

# Common experimental discipline

## Independent units and locked evaluation

| Dataset | Training | Validation | Prospective DEV evaluation | Locked |
|---|---:|---:|---:|---:|
| UCI-HAR | 12 participants | 3 | 6 | 9 |
| LibriSpeech dev-clean | 24 speakers | 4 | 12 | — |
| FSDD | Unused | Unused | Unused | 2 speakers untouched |

For UCI-HAR, the existing seven-fold manifest gives the prospective evaluation participants as 8, 11, 19, 21, 29 and 30.

Use paired per-participant or per-speaker differences. Perform exact paired sign-flip tests where practical and report participant-cluster bootstrap intervals. Six prospective UCI participants provide limited inferential resolution. Treat these results as screening evidence.

No significance calculation may treat overlapping windows, samples, packets, interventions or repeated seeds as independent people.

## Runtime enforcement

Allocate one A800 with a hard cumulative 45-minute budget.

| Stage | Minutes |
|---|---:|
| B3 | 8 |
| B1 | 17 |
| B2 | 18 |
| Reserve | 2 |
| **Maximum** | **45** |

Perform dataset preparation, calibration, classical coefficient coding, GF(256) construction and CPU numerical verification before reserving the GPU.

Time GPU stages using synchronized wall-clock measurements. If throughput falls short, reduce matched training schedules together. Preserve the strongest baseline and the discriminating intervention. An undertrained comparison remains inconclusive.

## Final panel verdict

| Criterion | B1 | B2 | B3 |
|---|---|---|---|
| Exact mathematical result | Strong | Strong, conditional | Strong |
| Causal discrimination | Strong | Excellent | Strong |
| Real-signal readiness | Verified | FLAC preparation pending | Verified |
| Preliminary numerical evidence | Feasibility verified | CPU timing verified | Physical gain measured |
| Classical baseline threat | High | Very high | High |
| Recommended disposition | **Advance** | **Conditional advance** | **Advance first** |

**B3 is my Round 14 nomination.** Its central experiment can fail cleanly against a computationally inexpensive geometric competitor, and its principal mechanism already has measurable support on real training-participant signals.

B1 is the best controlled test of whether repeated constraint projection deserves additional scientific attention. B2 has the strongest causal distinction, provided the research claim remains restricted to playback-dependent recovery decisions and the complete audio ingestion and deadline pipeline is verified.