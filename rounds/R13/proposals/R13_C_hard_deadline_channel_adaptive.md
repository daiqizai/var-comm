# Round 13 — Panel C | Hard-deadline channel-adaptive AI

I would advance three proposals that target different parts of the AI system.

| Proposal | Channel intervention | AI decision that changes | Main scientific risk |
|---|---|---|---|
| **1. Decode Before You Know** | Dispersion of early packet arrivals | Structure of the learned representation | Classical layered erasure coding suffices |
| **2. Commit Before Depth** | Temporal correlation of modality availability | Which neural computation to execute speculatively | A universal fusion backbone suffices |
| **3. Correct the Past Without Replaying It** | Alignment of reordered packets with loss bursts | How a generative model updates its conditioning history | Classical decoder-state restoration suffices |

**My ranking is 2 > 3 > 1.** Proposal 2 has the cleanest decision-theoretic prediction. Proposal 3 offers a particularly strong matched-trace experiment. Proposal 1 faces the strongest classical coding competition.

## First, an actual compute feasibility check

I measured inference costs locally to establish plausible hard deadlines for these proposals.

The implementation uses single-threaded FP32 OpenBLAS on an Intel Xeon Platinum 8350C, pinned to one logical CPU, with 20 warm-up executions and 500 timed executions per configuration. The networks are residual token-mixing and channel-mixing MLPs with nonlinear activations.

| Computation | Minimum | Median | P99 |
|---|---:|---:|---:|
| 1. Image reconstruction backbone | 27.25 ms | 27.96 ms | 50.21 ms |
| 1. Late reconstruction head | 6.55 ms | 6.72 ms | 13.25 ms |
| 2. RGB speculative backbone | 25.39 ms | 26.27 ms | 51.57 ms |
| 2. Depth fusion head | 6.64 ms | 6.88 ms | 12.93 ms |
| 3. Speech concealment network | 4.63 ms | 4.73 ms | 8.42 ms |
| 3. Received speech decoding | 0.0016 ms | 0.0017 ms | 0.0020 ms |
| 1. Small buffered competitor | 7.32 ms | 7.45 ms | 15.90 ms |
| 2. Small buffered competitor | 7.28 ms | 7.39 ms | 8.72 ms |
| 3. Small buffered competitor | 0.269 ms | 0.273 ms | 0.279 ms |

These are **measured computational prototypes with synthetic inputs and untrained weights**. No benchmark accuracy results are claimed. The measurements establish feasibility for the specified implementation, without establishing a hardware-independent inference lower bound. The proposed experiments must remeasure trained models and charge all additional runtime overhead.

Crucially, the smaller buffered competitors are genuinely feasible. All three proposals must beat them.

### Common experimental contract

- Abstract packet-erasure and packet-delay channels exclusively.
- Zero reverse-link bits, zero ACKs, zero pilots, zero retransmissions.
- Fixed packet lengths and explicitly charged headers.
- One receiver inference worker. No hidden accelerator, parallel speculative branch, or unlimited background computation.
- Channel laws are known offline. Future realizations are unobserved.
- Each completed output incurs a bounded graded loss \(L\in[0,1]\). A deadline miss incurs \(L=1\).
- All numerical accuracy improvements below are **preregistered predictions**, not experimental findings.

---

# Proposal 1 — Decode Before You Know

### Deadline-induced restructuring of learned multiple-description representations

## 1. Scientific question and causal timing contract

**Three-minute question.** Suppose two channels deliver exactly the same packets before the deadline, with the same mean number arriving early. Can variability in early arrivals force an image encoder to change the internal organization of its representation because the receiver must perform most of its neural reconstruction before knowing the final received subset?

The proposed mechanism is a shift between:

- **Concentrated representation:** learned features optimized for reconstruction from a relatively predictable number of early descriptions.
- **Distributed representation:** semantic and spatial information dispersed across many descriptions, with a lightweight residual decoder able to incorporate subsequently received information.

The scientific question concerns whether the optimal learned source representation changes even when the final received information is held constant.

### Timing contract

Each independent job reconstructs one \(512\times512\) RGB image.

| Time | Event |
|---|---|
| \(-80\) ms | Image available to sender. Identical 80 ms source-encoding budget for every method. |
| \(0\) ms | Sender releases all 64 packets. |
| \(t_1=4\) ms | Receiver observes early packet subset \(E\), including packet identifiers. |
| \(4–82\) ms | Receiver executes its expensive reconstruction backbone. |
| \(t_2=82\) ms | Remaining successful packets arrive. |
| \(82–100\) ms | Receiver executes the late correction head. |
| **\(T_{\mathrm{deadline}}=100\) ms** | RGB reconstruction becomes irrevocable. |
| \(120\) ms | Next transmission opportunity. |

The measured reference backbone uses 256 tokens, 256 hidden dimensions and six mixing blocks. Its late head incorporates the final packet values and availability masks into the cached representation.

Even the fastest observed full backbone violates the waiting budget:

\[
82+27.25=109.25>100\text{ ms}.
\]

The staged reference computation fits using the measured P99 costs:

\[
4+50.21<82,\qquad 82+13.25<100.
\]

Actual overruns remain chargeable.

**Wrong-decision cost.** An excessively concentrated representation can leave the expensive early computation without enough spatial or semantic information. Excessive dispersion can sacrifice reconstruction precision when early delivery is predictable.

For normalized RGB pixels, define

\[
d=\frac{\|x-\hat x\|_2^2}{3HW},
\qquad
L_1=\frac{d}{d+(8/255)^2}.
\]

This gives a continuous bounded distortion, with ordinary PSNR reported secondarily.

## 2. Quantitative phenomenon and prediction

### Exact communication accounting

| Item | Quantity |
|---|---:|
| Packets | 64 |
| Payload per packet | 256 bytes |
| Header per packet | 4 bytes, comprising frame and description IDs |
| Total transmitted | 133,120 bits/image |
| Payload rate | 0.500 bits/pixel |
| Successful packets | Exactly 32 |
| Successfully received payload | Exactly 65,536 bits |
| Feedback | 0 bits |

Generate a uniformly random final successful set \(S\) of 32 packets. Couple both channels using exactly the same \(S\).

| Channel | Early count \(K=|E|\) | Late count | \(\mathbb E[K]\) | \(\operatorname{Var}(K)\) |
|---|---:|---:|---:|---:|
| Predictable \(P\) | 16 | 16 | 16 | 0 |
| Dispersed \(D\) | 8 or 24, equiprobably | 24 or 8 | 16 | 64 |

Conditional on \(K\), choose \(E\) uniformly from \(S\).

Every packet has exactly the same marginal probability under both channels of being early, late or erased:

\[
(P_{\rm early},P_{\rm late},P_{\rm erased})
=(0.25,0.25,0.50).
\]

The final received packet set is pathwise identical.

### Analytical phenomenon

For a representation requiring the equivalent of 16 independent packet descriptions before its main decoder becomes fully useful, define the early information shortfall

\[
J(K)=(16-K)_+.
\]

Then

\[
\mathbb E_P[J]=0,\qquad
\mathbb E_D[J]=4.
\]

The dispersed channel incurs an average early shortfall of 8,192 payload bits despite identical mean early throughput.

This establishes a nonlinear information-availability effect. Whether it requires learned representation restructuring remains the research question.

### Verifiable prediction

Train encoders \(f_P,f_D\) independently against the two channel laws, with identical decoder capacity, parameter budget and training exposure.

Let \(R_q(f)\) denote optimized test loss under channel \(q\).

Predict the crossover

\[
R_D(f_P)-R_D(f_D)\geq0.015
\]

and

\[
R_P(f_D)-R_P(f_P)\geq0.005.
\]

Require the dispersed-channel design also to improve bounded loss by at least 0.010 over the strongest classical layered-code competitor.

## 3. Competing explanations

**H1 — Representation restructuring.** Early-arrival dispersion changes which source features should be independently decodable. The dispersed-channel encoder learns broader spatial coverage and greater redundancy in globally important features.

**H2 — Ordinary unequal error protection.** Both channels prefer essentially the same learned source representation. A conventional progressive bitstream with optimized erasure protection explains the entire effect.

## 4. Decisive discriminating intervention

Run an encoder–decoder transplantation experiment.

1. Freeze \(f_P\), then fully retrain the early decoder, late head and packet protection for \(D\).
2. Freeze \(f_D\), then similarly optimize for \(P\).
3. Allow optimized systematic and nonsystematic linear mixing across all 64 packets.
4. Compare against end-to-end retrained source representations.
5. Repeat after relaxing the deadline to 160 ms, permitting full buffered reconstruction.

H1 predicts that freezing the encoder causes an irreducible crossover penalty under the tight deadline, which substantially contracts when the deadline is relaxed.

Measure representation structure directly through reconstruction from random subsets, spatial coverage of individual descriptions, and redundancy of independently decoded low-frequency features.

## 5. Killer baselines and kill criterion

| Classical attack | Required implementation |
|---|---|
| Buffered fusion | Measured 7.45 ms median small decoder, plus the best architecture found under the 18 ms final window |
| Layered coding | Progressive source coding with optimized Reed–Solomon/MDS protection across arbitrary importance layers |
| Multiple-description coding | Optimized transform-domain descriptions with side and central distortion objectives |
| Block packing | Full-image coding, arbitrary within-image permutation and simultaneous coding of 3, 4 and 8 images where release times permit |
| Interleaving | Depths 4, 8, 16 and 64 |
| Causal precoding | Rate-one invertible mixing, systematic Polar transforms and zero-pilot causal decoding |
| Dynamic programming | Exact optimization of discrete protection-layer allocations under the specified channel distribution |

The exchangeable early subset makes fixed packet permutation ineffective in distribution. Arbitrary coding across packet contents remains a serious competitor.

Classical multiple-description coding already addresses side and central reconstruction quality, making it an essential prior-art baseline. [Goyal, Multiple Description Coding](https://www.cs.ubc.ca/~krasic/cse585/Goyal_2001_MD.pdf)

**Kill the proposal if** optimized layered coding recovers the gain, frozen-encoder retraining eliminates the crossover, or a deadline-feasible buffered model matches the proposed system within 0.005 bounded loss.

The effect must also survive payload budgets of 0.25, 0.5 and 1.0 bits/pixel.

## 6. Public benchmark and statistical unit

- **Benchmark:** [DIV2K official dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/), using the 800 training images and 100 validation images, with development tuning confined to the training partition.
- **Independent unit:** Original source image. Aggregate crops and channel repetitions within each image.
- **Primary objective:** Mean bounded RGB distortion \(L_1\).
- **Secondary objectives:** PSNR, MS-SSIM, reconstruction quality versus early packet count, deadline-miss rate.
- **Statistical test:** Paired image-cluster bootstrap over the channel-by-encoder interaction.

**Assessment:** High novelty potential, high classical-baseline risk.

---

# Proposal 2 — Commit Before Depth

### Channel persistence changes which neural computation should be executed before a modality arrives

## 1. Scientific question and causal timing contract

**Three-minute question.** A robot has its local RGB image immediately, while a remote depth image may arrive shortly before the semantic-segmentation deadline. Should it spend its main inference budget building the strongest possible RGB-only representation, or building an intermediate representation specialized for subsequent depth fusion?

Two channels can deliver precisely the same fraction of depth images while making opposite speculative computations optimal.

The AI action is the choice between two equally expensive experts:

- \(R\): RGB-specialist computation, strong without depth.
- \(F\): fusion-ready computation, optimized to preserve information useful for late depth integration.

Both experts possess late heads for both modality outcomes. Neither is artificially prevented from using depth.

### Timing contract

| Time | Event |
|---|---|
| \(0\) ms | Remote sensor releases depth packets. |
| \(t_1=4\) ms | Local RGB tensor becomes available. Receiver knows previous depth-delivery outcomes. |
| \(4\) ms | Receiver selects \(R\) or \(F\). |
| \(4–82\) ms | Selected backbone executes once. |
| \(t_2=82\) ms | Current depth frame arrives completely or its erasure is observed. |
| \(82–100\) ms | Selected expert's corresponding output head executes. |
| **\(T_{\mathrm{deadline}}=100\) ms** | Segmentation logits must be committed. |
| \(120\) ms | Next job begins. |

The reference architecture uses \(256\times256\) local RGB and remote depth inputs, a 256-token RGB backbone and a late head producing \(64\times64\) logits for 37 semantic classes.

Measured timing:

\[
82+25.39=107.39>100\text{ ms},
\]

whereas speculative execution satisfies

\[
4+51.57<82,\qquad82+12.93<100.
\]

To prevent computing both experts during the available early interval, impose a common inference budget of **one six-block backbone plus one output head**, enforced through measured operation counts and an equivalent compute allowance for competing architectures. Any cheaper adaptive split or shared trunk is permitted within that allowance.

**Wrong-decision cost.** Fusion-ready computation can sacrifice RGB-only discrimination when depth disappears. RGB-specialized computation can discard geometric information that would have complemented a subsequently delivered depth frame.

Use normalized pixelwise multiclass Brier loss:

\[
L_2=\frac{1}{2|\Omega|}
\sum_{i\in\Omega}
\|p_i-e_{y_i}\|_2^2\in[0,1].
\]

Here \(\Omega\) contains valid annotated pixels.

## 2. Quantitative phenomenon and prediction

### Exact communication accounting

| Item | Quantity |
|---|---:|
| Depth resolution | \(256\times256\) |
| Quantization | 16 bits/pixel |
| Number of packets | 64 |
| Payload per packet | 2,048 bytes |
| Header per packet | 4 bytes |
| Total transmitted | 1,050,624 bits/frame |
| Mean successful payload | 524,288 bits/frame |
| Reverse-link feedback | 0 bits |

The channel has an abstract frame-level common outage. All packets share the current delivery outcome \(Y_n\in\{0,1\}\).

Compare three stationary channels:

| Channel | \(P(Y_n=1\mid Y_{n-1}=1)\) | \(P(Y_n=1\mid Y_{n-1}=0)\) | Marginal delivery |
|---|---:|---:|---:|
| Persistent | 0.9 | 0.1 | 0.5 |
| IID | 0.5 | 0.5 | 0.5 |
| Alternating | 0.1 | 0.9 | 0.5 |

Depth delivery is independent of scene content. The receiver learns \(Y_{n-1}\) by observing its own previous input.

### Exact decision boundary

For RGB observation \(x\), define the conditional expert regrets

\[
a(x)=\ell_{F,0}(x)-\ell_{R,0}(x),
\]

\[
b(x)=\ell_{R,1}(x)-\ell_{F,1}(x).
\]

Suppose \(a(x),b(x)>0\). Let

\[
q_n=P(Y_n=1\mid Y_{1:n-1}).
\]

The optimal speculative action is

\[
\boxed{
F\quad\Longleftrightarrow\quad
q_n>\frac{a(x)}{a(x)+b(x)}
}
\]

The exact cost of choosing the wrong expert is

\[
\Delta(x,q)=|(1-q)a(x)-qb(x)|.
\]

This is a causal, measurable decision boundary.

### Numerical prediction

Consider the following illustrative risk table, which the benchmark must independently estimate.

| Expert | Depth missing | Depth received |
|---|---:|---:|
| RGB specialist \(R\) | 0.160 | 0.140 |
| Fusion-ready \(F\) | 0.200 | 0.100 |

Here \(a=b=0.040\), giving threshold \(q^\star=0.5\).

The best fixed expert has expected loss \(0.150\).

Under the persistent channel:

\[
\begin{aligned}
R_{\mathrm{adaptive}}
&=\tfrac12(0.1\cdot0.200+0.9\cdot0.100)\\
&\quad+\tfrac12(0.9\cdot0.160+0.1\cdot0.140)\\
&=0.134.
\end{aligned}
\]

The predicted improvement is **0.016 absolute Brier loss**, or 10.7% relative.

Under the alternating channel, the optimal action reverses for the same previous delivery observation. Under IID delivery, previous outcomes provide no decision value.

The empirical target is an improvement of at least 0.008 over the best channel-blind, compute-matched model.

## 3. Competing explanations

**H1 — Irreversible specialization of neural computation.** The representation that best supports RGB-only inference differs materially from the representation that best supports late depth fusion. Temporal channel information has value because the receiver commits computation before observing the modality outcome.

**H2 — Universal representation sufficiency.** A sufficiently well-trained shared backbone retains enough information for both outcomes. Ordinary modality dropout, gated fusion or a shallow universal adapter eliminates the benefit of speculative specialization.

## 4. Decisive discriminating intervention

Use a factorial experiment with channel persistence and computational commitment as independent factors.

| Intervention | H1 prediction |
|---|---|
| Persistent → alternating, same marginal delivery | Optimal action reverses conditional on the previous delivery |
| Shuffle delivery histories within the evaluation set | Speculative advantage collapses |
| Replace specialized backbones with a universal backbone | A measurable residual specialization advantage remains |
| Relax deadline to 160 ms | Receiver can observe depth before executing the expensive expert, reducing speculative value |
| Give the receiver perfect current-outcome knowledge as an offline oracle | Establishes the maximum attainable value of prediction |

For the primary history-shuffle experiment, preserve each image, its actual current depth outcome, and its packet contents. Only the history supplied to the gate changes.

Estimate \(a(x)\) and \(b(x)\) using held-out counterfactual executions of both experts. Test whether observed routing reversals occur around the derived threshold.

## 5. Killer baselines and kill criterion

1. **Full buffered fusion.** Include it at the relaxed deadline and score its actual misses under 100 ms.
2. **Small buffered fusion.** The measured two-block, width-64 competitor completes in 7.39 ms median and 8.72 ms P99.
3. **Universal multimodal network.** Use modality dropout, shared early features, uncertainty-aware fusion and distillation.
4. **Early-exit network.** Allow an architecture to decide dynamically how much compute to reserve for late depth.
5. **Predictive compression.** Permit alternative depth compression, causal differential coding, priority packetization and redundant feature transmission at the same wire budget.
6. **Block and temporal coding.** Test depths 4, 8 and 16 with causal release times and the same per-frame deadline.

### Exact Bellman comparison

There is no sender-side ACK or transmission action. Nevertheless, this proposal has an especially clean dynamic-programming control.

For the two-expert action set,

\[
V_n(h,x)=\min_{a\in\{R,F\}}
\left[
\mathbb E[\ell(a,Y_n,x)\mid h,x]
+
\mathbb E[V_{n+1}\mid h,x]
\right].
\]

Current expert selection does not affect channel evolution, future observations or future compute budgets. The continuation term is identical for both actions.

Consequently, the one-step Bayes policy is exactly finite-horizon Bellman-optimal for this action set.

**The scientific contribution cannot be a claim of outperforming this DP.** It must be the discovery and verification of the representation-dependent loss crossover that makes the optimal AI decision channel-dependent.

Also compare the enlarged action set containing shared trunks, early exits and alternative feature allocations under the same resource budget.

**Kill the proposal if any of the following occurs:**

- The strongest universal backbone comes within 0.003 bounded loss.
- Estimated expert regrets rarely have opposite preferences across delivery outcomes.
- The action fails to reverse between persistent and alternating channels.
- A buffered compressed model matches the adaptive system.
- The improvement disappears after equalizing total trained parameters and active computation.

## 6. Public benchmark and statistical unit

- **Benchmark:** [SUN RGB-D official benchmark](https://rgbd.cs.princeton.edu/), using the standard 37-class semantic-segmentation task. The conventional split contains 5,285 training and 5,050 testing images. [Segmentation protocol reference](https://openaccess.thecvf.com/content/WACV2025/papers/Wan_Sigma_Siamese_Mamba_Network_for_Multi-Modal_Semantic_Segmentation_WACV_2025_paper.pdf)
- **Independent unit:** Original physical scene or capture sequence, clustering related views where identifiers permit.
- **Primary objective:** Pixelwise Brier loss \(L_2\).
- **Secondary objectives:** mIoU, calibration, route-selection regret, deadline-miss rate.
- **Statistical test:** Paired scene-cluster bootstrap with channel traces independently randomized across scenes. Report results separately by capture sensor.

**Assessment:** Best first experiment. The action reversal provides an unusually strong falsifiable signature.

---

# Proposal 3 — Correct the Past Without Replaying It

### Reordered speech packets induce selective revision of generative conditioning

## 1. Scientific question and causal timing contract

**Three-minute question.** A speech receiver has already generated and played several missing frames. An authentic packet from 80 ms ago now arrives. Should the neural generator overwrite its historical conditioning with the authentic signal, preserve the synthetic trajectory the listener has already heard, or selectively combine the two?

A late packet can be useless for its own deadline yet valuable for future generation.

The proposed receiver maintains two histories:

- \(H^{\mathrm{played}}\), the immutable waveform actually delivered to the listener.
- \(H^{\mathrm{evidence}}\), the best subsequently available observations of past speech.

The neural generator decides how strongly to revise its conditioning according to packet age, burst position, disagreement between the histories and the predicted continuation uncertainty.

### Timing contract

Speech is sampled at 16 kHz in 20 ms frames containing 320 samples.

All timestamps below are relative to the release of frame \(n\), after its samples have been captured.

| Time | Event |
|---|---|
| \(0\) ms | Sender releases current speech packet \(n\). |
| \(t_1=2\) ms | A reordered packet from frame \(n-4\) may arrive. |
| \(2–19.5\) ms | Receiver updates its evidence history and speculatively generates frame \(n\). |
| \(t_2=19.5\) ms | Current packet arrives if successful. Otherwise the erasure becomes known. |
| \(19.5–20\) ms | Decode the received waveform or commit the speculative concealment. |
| **\(T_{\mathrm{deadline}}=20\) ms** | Playback is irreversible. |

A reordered packet has an absolute delay of \(4(20)+2=82\) ms.

The measured concealment prototype has a 32-frame context, two waveform histories plus availability indicators, width 256 and eight mixing blocks.

Waiting to determine the current erasure and then performing full generation violates the deadline:

\[
19.5+4.63=24.13>20\text{ ms}.
\]

Speculative generation is feasible:

\[
2+8.42<19.5\text{ ms}.
\]

Received-frame ADPCM decoding requires approximately 0.002 ms at P99.

A small buffered generator taking 0.273 ms median remains a mandatory competitor.

**Wrong-decision cost.** Overwriting history can create phase discontinuities relative to the audio already played. Ignoring authentic late evidence can prolong pitch, phonetic or spectral errors through the remainder of the burst.

For clean waveform \(s_n\), played waveform \(\hat s_n\), and nonnegative spectral magnitude vectors \(m_n,\hat m_n\), define

\[
D(u,v)=
\frac{\|u-v\|_2^2}
{2\|u\|_2^2+2\|v\|_2^2+\epsilon}.
\]

Define a bounded boundary distortion using the first-sample transition,

\[
B_n=
\min\left(
1,
\frac{|(\hat s_n[0]-\hat s_{n-1}[-1])-
(s_n[0]-s_{n-1}[-1])|}{0.1}
\right),
\]

with amplitudes normalized to \([-1,1]\).

The primary graded loss is

\[
L_3=0.35D(s_n,\hat s_n)
+0.45D(m_n,\hat m_n)
+0.20B_n.
\]

Use a fixed Hann-window magnitude spectrum for \(m_n\).

## 2. Quantitative phenomenon and prediction

### Exact communication accounting

| Item | Quantity |
|---|---:|
| Samples per packet | 320 |
| ADPCM payload | 160 bytes |
| Independent decoder-state initialization | 4 bytes |
| Sequence and stream header | 4 bytes |
| Total packet | 168 bytes |
| Wire rate | 67.2 kbit/s |
| Reverse-link feedback | 0 bits |

Independent packet initialization ensures that the experiment does not manufacture a gain by making standard decoding unnecessarily state-dependent.

### Matched-channel construction

Generate alternating good runs and loss bursts.

- Good-run length uniformly drawn from 48 through 88 frames.
- Burst length \(L\in\{10,12,14\}\), equiprobably.
- Every good-run packet arrives at 19.5 ms.
- Exactly four packets in each loss burst arrive 82 ms after their release.
- Remaining burst packets are permanently erased.

Compare two channels on the **same speech and same complete on-time delivery mask**.

| Property | Early-burst repair \(A\) | Tail-burst repair \(B\) |
|---|---|---|
| Reordered packets | First four packets of each burst | Last four packets of each burst |
| Delay of each reordered packet | 82 ms | 82 ms |
| Mean on-time delivery | 85% | 85% |
| Mean delayed delivery | 5% | 5% |
| Mean permanent loss | 10% | 10% |
| Mean total eventual delivery | 90% | 90% |

The entire burst-length distribution, late-packet count and marginal delay distribution match.

### Analytical phenomenon

Index the missing frames within a burst from \(1\) to \(L\).

A delayed packet from position \(j\) becomes available before generation at position \(j+4\).

Under channel \(A\), authentic evidence starts arriving while concealment is still necessary.

Under channel \(B\), all reordered packets arrive after the missing run has ended.

Therefore, the number of missing outputs with at least one potential repair observation is

\[
N_A=L-4,\qquad N_B=0.
\]

In expectation,

\[
\frac{\mathbb E[N_A]}{\mathbb E[L]}
=\frac{8}{12}
=\frac23.
\]

Thus two channels with identical on-time losses and identical eventual throughput differ in whether authentic late evidence can influence two-thirds of the missing output frames.

### Verifiable prediction

Let \(G_q\) be the reduction in mean missing-frame loss obtained by dual-history conditioning relative to the strongest single-history receiver under channel \(q\).

Predict

\[
G_A\geq0.020,
\qquad
G_A-G_B\geq0.015.
\]

Require a positive improvement over the best classical state-restoration or replay implementation as well.

Report whole-stream loss separately to avoid exaggerating gains on the missing-frame subset.

## 3. Competing explanations

**H1 — Conditioning conflict.** The generator requires both the actual playback trajectory and the subsequently corrected evidence. Neither history alone is sufficient for high-quality continuation under a strict compute budget.

**H2 — Ordinary state correction.** Late information helps because it improves historical estimates. Classical decoder rollback, pitch resynchronization, cached-state correction or straightforward replacement fully accounts for the gain.

Late-frame state updating and pitch resynchronization already have substantial classical precedent. [Anderson and Gournay, Interspeech 2006](https://www.isca-archive.org/interspeech_2006/anderson06_interspeech.html)

## 4. Decisive discriminating intervention

Construct five receivers sharing the same active inference budget.

| Receiver | Conditioning operation |
|---|---|
| Ignore | Preserve generated history, discard late packets |
| Overwrite | Replace generated history with authentic late evidence |
| Replay | Restore a saved state and recompute the affected hidden trajectory |
| Fixed blend | Combine played and authentic histories using optimized deterministic weights |
| Learned dual history | Independently preserve executed playback and corrected evidence, with content-dependent conditioning |

Run every receiver on the same paired \(A/B\) traces.

Then perform two further interventions.

**Disagreement intervention.** Stratify late packets by disagreement between authentic and previously generated pitch, phase and spectral envelope. H1 predicts that the optimal conditioning strength changes systematically with the character of the disagreement.

**Playback-history intervention.** Give the model identical corrected evidence but vary the previously played concealment using independent causal generators. Test whether the optimal continuation changes even after authentic past observations are fixed.

The second intervention directly tests whether the immutable playback trajectory contains decision-relevant information beyond corrected historical evidence.

## 5. Killer baselines and kill criterion

| Baseline | Requirement |
|---|---|
| Buffered generation | Full reference model and the measured 0.273 ms lightweight concealment model |
| Classical PLC | Pitch extrapolation, waveform similarity, overlap-add and phase resynchronization |
| State rollback | Cached decoder states, selective recomputation and time-budgeted replay |
| Probabilistic smoothing | Fixed-lag estimation followed by a compute-matched causal generator |
| Redundancy | Optimized previous-frame redundancy, cross-frame parity and alternative source coding at 67.2 kbit/s |
| Interleaving | Depths 4, 8, 16 and 32, including their actual playout delay |
| Causal precoding | Rate-one differential/source transforms and causal streaming erasure codes |
| Dynamic programming | Exact finite-horizon selection among discrete repair actions where the state and action model permits exact solution |

All replay costs are measured and charged. Replaying four full reference generations would require at least \(4(4.63)=18.52\) ms using the fastest observed generation cost, exceeding the 17.5 ms speculative interval. Efficient cached or partial replay is explicitly permitted.

**Kill the proposal if:**

- An optimized overwrite, replay or classical phase-correction receiver comes within 0.005 missing-frame loss.
- Dual-history conditioning provides comparable improvement under tail-burst repair.
- The apparent gain disappears with optimized same-rate forward redundancy.
- The effect exists only for the four-frame delay and fails at delays of 2, 6 and 8 frames with appropriately extended bursts.
- The small buffered generator matches the proposed receiver.

## 6. Public benchmark and statistical unit

- **Benchmark:** [LibriSpeech official OpenSLR repository](https://www.openslr.org/12/), using training partitions for learning and test-clean and test-other for evaluation.
- **Independent unit:** Speaker. Aggregate sentences, bursts and repeated channel draws within speaker.
- **Primary objective:** Mean \(L_3\) on missing frames, with whole-stream \(L_3\) as a co-reported endpoint.
- **Secondary objectives:** STOI, log-spectral distortion, boundary discontinuity magnitude, intelligibility degradation and deadline-miss rate.
- **Statistical test:** Speaker-cluster paired bootstrap of the repair-policy-by-channel interaction.

**Assessment:** Strong mechanism-isolation experiment, provided the classical state-repair challenge is taken seriously.

---

# Cross-proposal survival requirements

I would impose the following acceptance conditions before treating any proposal as a credible Layer-2 result.

| Requirement | Proposal 1 | Proposal 2 | Proposal 3 |
|---|---|---|---|
| Explicit hard deadline | 100 ms | 100 ms | 20 ms |
| Late observation | 82 ms | 82 ms | 19.5 ms |
| Remaining compute window | 18 ms | 18 ms | 0.5 ms |
| Fastest measured relevant full computation | 27.25 ms | 25.39 ms | 4.63 ms |
| Feasible lightweight buffered competitor | Yes | Yes | Yes |
| Equal mean reliability | Exact | Exact | Exact |
| Zero ACK/pilot bits | Yes | Yes | Yes |
| Main AI decision | Representation structure | Speculative expert | Generative conditioning |
| Main falsifier | Layered MDS coding | Universal shared trunk | Classical state replay |

For all three, use at least five training seeds, held-out channel traces, paired 95% cluster-bootstrap confidence intervals and a separate deadline sweep. Require the confidence interval for the primary interaction to exclude zero, alongside the specified practical improvement threshold.

Repeat timing on optimized implementations. If compilation, quantization or architecture optimization makes buffered full inference feasible at the original deadline, it becomes a legitimate competitor immediately. Report the originally specified deadline result even if the hypothesis fails.

## Final recommendation

**Advance Proposal 2 first.** Its central result can be stated as a precise scientific claim:

> Holding average modality availability, communication rate and inference resources fixed, reversing channel temporal correlation reverses the optimal pre-arrival neural computation.

Proposal 3 is the strongest alternative for research centered on streaming generation and packet reordering. Proposal 1 is worth retaining as the more ambitious representation-learning direction, with an early termination experiment against optimized progressive MDS coding.