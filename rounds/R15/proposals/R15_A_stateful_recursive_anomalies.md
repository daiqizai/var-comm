# Round 15 · Panel A — Layer 1 Counterexample Proposals

**Research objective.** Establish experimentally reproducible reversals between reconstruction quality and execution quality in three real systems with fundamentally different forms of receiver memory.

| Priority | Proposal | Executable receiver | Intuition challenged | Primary independent unit |
|---|---|---|---|---|
| **1** | Session-boundary coding | SQLite streaming session queries | More accurate timestamps produce more accurate sessions | Gowalla user |
| **2** | Rotation-aware error feedback | Recursive quaternion integration | Canceling cumulative componentwise error prevents trajectory drift | WISDM participant |
| **3** | Connectivity-aware predictive refresh | Stateful binary-mask decoder and connected-component labeling | Better prediction and additional parity preserve executable image structure | COCO image |

**Verification status.** I checked the public dataset descriptions and executable-system documentation. I also executed small, self-contained mathematical counterexamples for all three mechanisms, including an actual SQLite window-query calculation. The real-data results below are prospective predictions with preregistered rejection criteria. No confirmation data were accessed, no files were written, and no Git operations were performed.

---

# 0. Shared experimental contract

These requirements apply to all three proposals.

### 0.1 Exact wire accounting

Use four fixed-size, application-layer erasure packets per source block. Each packet contains a two-byte header.

| Header field | Bits |
|---|---:|
| Block sequence number, modulo 256 | 8 |
| Packet index | 2 |
| RS information dimension \(k\), encoded as \(k-1\) | 2 |
| Codec profile | 4 |
| **Total** | **16** |

For payload size \(P\) bytes, every method consumes exactly

\[
B_{\mathrm{wire}}=4(P+2)\text{ bytes/block},
\qquad
B_{\mathrm{source}}\leq 8kP\text{ bits/block}.
\]

Use systematic shortened RS\((4,k)\) over GF(256), including \(k=4\) for uncoded transmission. Apply parity columnwise over the packet payloads.

- Charge every adaptive scale, selector, reference flag, entropy-coder termination, restart, exception, escape and codebook update.
- Pad unused bytes. No borrowing from subsequent blocks.
- A variable-length codec must fall back to a valid coarser representation before overflow. Dropping difficult blocks without scoring them is forbidden.
- For unequal protection, partition payload columns into independently protected groups. Charge dynamically selected partition descriptions.
- Fixed decoder algorithms and numerical constants are common protocol definitions. Dataset-trained tables, codebooks and neural weights require an additional fully charged evaluation, including their serialized initialization cost within the finite session budget.
- A learned codec that wins only with free model distribution cannot support the primary coding claim.

The packet-erasure interface supplies known erasure positions. There is no feedback channel or transmitter access to realized erasures.

### 0.2 Causality and receiver memory

Every experiment includes four distinct encoder classes.

| Class | Available information |
|---|---|
| \(S\) | Current source block only |
| \(C_0\) | Current block and causal encoder/receiver history, zero future blocks |
| \(C_1\) | Same history plus one future block |
| \(C_2\) | Same history plus two future blocks |

All receive the same block delivery deadline within each comparison. Report the extra latency of \(C_1,C_2\) separately.

Use the strongest feasible stateful \(C_0\) competitor, including closed-loop quantization. For \(C_1,C_2\), use bounded beam search over the same representation family.

A gain attributable entirely to \(C_1\) or \(C_2\) cannot establish a causal-memory claim.

### 0.3 Universal hostile baseline battery

Every proposal must face the following families, even where specialized competitors appear stronger.

1. Exact sufficient-statistic entropy coding with a deterministic lossy fallback.
2. Shifted uniform and nonuniform scalar quantization, including cumulative error feedback.
3. DPCM with optimized Rice parameters, escape paths and restart periods.
4. DCT and calibration-fitted KLT with bit allocation and every feasible RS dimension.
5. Descriptor-free unequal protection, including reallocating every proposed metadata bit or byte to ordinary source precision or parity.
6. Residual VQ and a small task-trained encoder, subject to the model-cost rule.
7. Execution-aware causal closed-loop coding and matched short-horizon search.

Do not require a method to transmit redundant statistics and observations when one representation alone suffices. Whenever both are transmitted, reconstruct a feasible source object and execute the receiver on that object.

### 0.4 Common channel and inference protocol

Use three preregistered conditions.

- **Clean:** no erasures.
- **Independent:** packet erasure probability \(0.08\).
- **Burst:** a two-state erasure generator with mean bad-state duration four packets and stationary bad-state probability \(0.08\). Use deterministic erasure in the bad state.

The generator is exclusively a channel stressor. All source observations and receiver executions come from real datasets.

Generate 16 paired traces per independent unit, with common seeds across codecs. Average over traces before statistical inference.

Use only explicitly eligible development records. Create disjoint calibration and evaluation units *within that development pool*. Never open locked confirmation partitions to determine eligibility or tune parameters.

For a lower-is-better execution loss \(L\), estimate

\[
G=1-\frac{\sum_u L_{\mathrm{proposed},u}}
               {\sum_u L_{\mathrm{competitor},u}}.
\]

Give each independent unit equal weight, using normalized per-unit losses. Use 10,000 paired unit-bootstrap resamples and Holm correction across the three primary hypotheses. Channel realizations, individual samples and overlapping windows are not independent statistical units.

**Two claims must be adjudicated separately.**

- **Anomaly claim:** an identified lower-reconstruction-error codec executes worse.
- **Coding claim:** the proposed method also beats the strongest admissible competitor.

The second claim can fail while the first survives.

---

# Proposal 1 — Encode the gaps that determine thousands of SQL answers

## 1.1 Intuition overturned and three-minute scientific question

> At identical wire rate, can a codec deliberately reconstruct most check-in intervals less accurately while answering substantially more historical sessionization queries correctly?

Consider a location-history service whose receiver must support retrospective queries such as whether two check-ins belong to the same session under a user-selected inactivity threshold.

A conventional timestamp codec attempts to preserve every timestamp or gap accurately. However, a single inaccurately reconstructed gap can split or merge entire groups of check-ins.

The proposed encoder spends precision according to the number of historical queries affected by each gap.

### Contract

| Item | Specification |
|---|---|
| Dataset | SNAP Gowalla |
| Source | Consecutive integer-second check-in gaps |
| Source block | 16 gaps |
| Stream length | 128 gaps per eligible user |
| Packet payload | \(P=2\) bytes |
| Wire cap | **16 bytes/block** |
| Clean source budget | 64 bits, or 4 bits/gap |
| Primary receiver | SQLite sessionization and range-maximum queries |
| Primary channel | Clean |
| Secondary channels | Independent and burst erasures |
| Causality | \(C_0\), with \(S,C_1,C_2\) comparisons |

The output is an executable history supporting thousands of interval and threshold combinations. A sender-side one-bit session classifier cannot answer this workload.

The [SNAP Gowalla release](https://snap.stanford.edu/data/loc-gowalla.html) contains 6,442,890 timestamped check-ins and identifies individual users.

---

## 1.2 Verified mathematical mechanism

Define the source gap representation

\[
x_t=\log_2(1+\Delta t_t).
\]

For check-ins \(i<j\), let

\[
M_{ij}=\max_{i<t\leq j}x_t.
\]

The two check-ins belong to the same inactivity-threshold session precisely when

\[
Q_{ij}(\tau)=\mathbf 1\{M_{ij}\leq\tau\}.
\]

This is executable using SQLite's aggregate window functions and running maximum operations. See the [SQLite window-function documentation](https://www.sqlite.org/windowfunctions.html).

### Exact identity

For a threshold uniformly distributed over \([0,T]\), with all gaps represented in that range,

\[
\int_0^T
\left|
Q_{ij}(\tau)-\widehat Q_{ij}(\tau)
\right|\,d\tau
=
|M_{ij}-\widehat M_{ij}|.
\]

Therefore, the integrated session disagreement is exactly

\[
L_{\mathrm{session}}
=
\frac{1}{T|\mathcal I|}
\sum_{(i,j)\in\mathcal I}
|M_{ij}-\widehat M_{ij}|.
\]

No Monte Carlo approximation over thresholds is needed.

Now suppose gap \(t\) is the unique maximum over several intervals, and perturbations preserve maximum identities. Its distortion is counted

\[
w_t=(t-p_t)(n_t-t)
\]

times, where \(p_t,n_t\) are the nearest larger elements to its left and right, using a fixed tie convention.

Thus, in this local region,

\[
L_{\mathrm{session}}\propto
\sum_t w_t|x_t-\widehat x_t|.
\]

A gap near the center can control quadratically many queries. An ordinary additive reconstruction objective assigns it unit weight.

**Important limitation.** The right-hand extent \(n_t-t\) generally depends on future arrivals. The formula establishes the mechanism. It cannot be used as an unrestricted oracle by the causal encoder.

### Verified reversal

I executed a small SQLite window-query witness on transformed gaps.

| | Original | Codec A | Codec B |
|---|---|---|---|
| Gap vector | \((2,7,2)\) | \((2,8,2)\) | \((1,7,1)\) |
| Total absolute reconstruction error | — | **1** | 2 |
| Total squared reconstruction error | — | **1** | 2 |
| Sum of range-maximum errors | — | **4** | **2** |

Codec B doubles reconstruction error and halves integrated session-query error.

This is an analytical witness, not evidence of the frequency or magnitude of the phenomenon on Gowalla.

---

## 1.3 Proposed Layer-1 coder

### Causal query-aware precision allocation

Maintain the monotone stack of prefix suffix-maxima at the encoder. Maintain the corresponding reconstructed stack separately.

For each block, generate a bounded set of candidate reconstructions. One particularly transparent 64-bit representation is

| Field | Bits |
|---|---:|
| Three-bit base representation for 16 gaps | 48 |
| Index of two refined positions among 120 possible pairs | 7 |
| Four refinement bits for each selected gap | 8 |
| Grid-shift flag | 1 |
| **Total** | **64** |

At lower RS dimensions, use separately specified coarser profiles.

Evaluate every possible refinement pair and both shifts. Candidate scores use the actual historical query discrepancies ending at the current block's observations.

\[
J_{C_0}(c)=
\sum_{j\in\mathrm{current}}
\sum_{i<j}
\left|M_{ij}-\widehat M_{ij}(c)\right|.
\]

Only past and current observations enter this expression.

For efficiency, combine equal suffix maxima into runs with multiplicities. The encoder never transmits these weights.

The decoder reconstructs one nonnegative gap sequence. All timestamps, sessions and running maxima are derived from it.

**No independently quantized session boundaries or incompatible timestamp summaries are sent.**

---

## 1.4 Competing explanations

**H1 — Historical query multiplicity.**  
A small number of gaps influence unusually many currently executable interval queries. Causal historical multiplicity explains the advantage.

**H2 — Ordinary heavy-tailed scalar coding.**  
The benefit comes from concentrating bits on large gaps. A magnitude-aware compander or shifted quantizer captures essentially the same gain without receiver-history modeling.

---

## 1.5 Decisive single-variable intervention

Hold fixed the candidate bitstreams, the number of refined positions, the scalar grids, the historical data structures, all channel traces and the number of executed scoring operations.

Calculate two scores for every candidate.

- **Historical score:** the full \(J_{C_0}\).
- **Local score:** the same range-maximum calculation restricted to intervals starting inside the current block.

Compute both scores in both arms. Change only which score selects the transmitted candidate.

Also include a magnitude-ranking control using the same candidates.

Under H1, retaining cross-block query influence should improve cross-block session answers even after controlling for large-gap magnitude. Under H2, the magnitude-based control should eliminate the difference.

A secondary diagnostic stratifies errors by the number of historical queries affected, using realized future multiplicity exclusively for post hoc analysis.

---

## 1.6 Deadliest baselines and preregistered KILL criteria

### Specialized competitors

- Entropy-coded exact integer-second gaps with Rice/DPCM and escape codes.
- Quantile scalar coding of log gaps.
- Shifted cumulative timestamp quantization with monotonicity enforcement.
- Direct transmission of session-boundary bitmaps for a fixed threshold grid.
- Cartesian-tree topology followed by entropy-coded maximum values.
- Direct suffix-maximum stack updates.
- Magnitude-weighted Lloyd–Max coding.
- Learned residual VQ trained on the integrated interval-query objective.
- Matched one-block and two-block beam search.

The direct tree and stack coders are particularly dangerous because range maxima are the receiver's actual sufficient statistics.

### Exact KILL criteria

Kill the **anomaly claim** unless the proposed clean-channel \(C_0\) coder simultaneously achieves

1. At least **10% higher** mean transformed-gap squared error than the reconstruction-optimized matched candidate coder.
2. At least **15% lower** integrated session disagreement.
3. A Holm-adjusted confidence interval excluding zero improvement.

Kill the **historical-memory mechanism** if removing cross-block history retains at least 80% of the execution improvement, or if the magnitude-only control falls within 3% of the proposed execution loss.

Kill the **coding claim** if the strongest admissible classical, direct-statistic or learned \(C_0\) baseline reduces the proposed advantage below 5%.

A win exclusively on long intervals must also survive the separately reported short, medium and long interval strata.

---

## 1.7 Dataset and feasibility

- Select 128 eligible development users with at least 129 chronologically ordered check-ins.
- Allocate 32 users to calibration and 96 to evaluation.
- Use the first 129 eligible chronologically ordered check-ins per user.
- Use the user as the statistical unit.
- Evaluate log-threshold ranges both across the full supported range and a predefined practically relevant subset.
- Execute representative results in an in-memory SQLite database. Cross-check the optimized vectorized calculation against SQLite before using it for the complete search.

At 128 gaps, there are only 8,256 intervals per user. The candidate search has 240 candidates per full-rate block.

**Estimated compute:** 5–9 CPU-minutes with batched range-maximum evaluation and cached candidates, including the direct-code comparisons. Use the GPU for optional learned controls.

**Why prioritize it:** the execution loss admits an exact identity, arbitrary retrospective queries prevent a cheap label shortcut, and the mechanism has an unusually strong history-ablation test.

---

# Proposal 2 — Componentwise error cancellation can increase recursive rotation drift

## 2.1 Intuition overturned and three-minute scientific question

> Can a gyro codec with worse instantaneous angular-increment reconstruction and deliberately nonzero componentwise residuals produce a more faithful recursive orientation trajectory?

Many low-rate codecs suppress drift by accumulating scalar quantization residuals and feeding them into later samples.

For three-dimensional rotation, increments are composed in a noncommutative group. A residual expressed in the wrong rotating frame may cease to represent the actual receiver error.

The experiment tests whether tracking *the receiver's orientation discrepancy* provides a genuine advantage over strong cumulative quantization.

### Contract

| Item | Specification |
|---|---|
| Dataset | UCI WISDM raw smartwatch gyroscope |
| Receiver | Recursive orientation integration using unit quaternions |
| Source block | 16 three-axis samples |
| Nominal block duration | 0.8 seconds at 20 Hz |
| Packet payload | \(P=6\) bytes |
| Wire cap | **32 bytes/block** |
| Clean source budget | 192 bits, or 4 bits/component |
| Primary channel | Clean |
| Output | Orientation trajectory at every sample |
| Primary causality | \(C_0\), including sample-causal feedback |

[UCI WISDM](https://archive.ics.uci.edu/dataset/507/wisdm%2Bsmartphone%2B) contains smartphone and smartwatch sensor streams for 51 participants performing 18 activities at a nominal 20 Hz.

The experimental reference is the recursively integrated original observation stream. This experiment measures communication-induced integration error and makes no claim about absolute physical orientation accuracy.

---

## 2.2 Verified mathematical mechanism

Let the observed rotation increment be

\[
U_t=\exp([x_t]_\times),
\quad
x_t=\omega_t\Delta t_t.
\]

The reference and decoded orientations evolve as

\[
R_t=R_{t-1}U_t,
\qquad
\widehat R_t=\widehat R_{t-1}\widehat U_t.
\]

Define the right-invariant discrepancy

\[
E_t=\widehat R_t^{-1}R_t.
\]

Its exact recursion is

\[
\boxed{E_t=\widehat U_t^{-1}E_{t-1}U_t.}
\]

Consequently, the increment that would eliminate the existing orientation discrepancy in one step is

\[
\widehat U_t^\star=E_{t-1}U_t.
\]

An additive error-feedback codec instead implicitly approximates the desired increment by adding a cumulative vector residual.

The Baker–Campbell–Hausdorff expansion gives

\[
\log(E_{t-1}U_t)^\vee
=
e_{t-1}+x_t+
\frac12 e_{t-1}\times x_t
+O(\|(e_{t-1},x_t)\|^3).
\]

The cross-product term disappears for commuting rotations. It can accumulate during changing-axis motion.

[SciPy's rotation composition implementation](https://docs.scipy.org/doc/scipy-1.15.3/reference/generated/scipy.spatial.transform.Rotation.__mul__.html) provides an independent executable reference for verifying the composition order.

### Verified reversal involving zero cumulative component error

Consider the repeated four-increment sequence

\[
(a,0,0),(0,b,0),(-a,0,0),(0,-b,0).
\]

Every four steps sum to zero, regardless of \(a,b\). The rotation product is generally nonidentity.

For its quaternion, the scalar component after one loop is exactly

\[
q_w=1-2\sin^2(a/2)\sin^2(b/2).
\]

I executed the following 64-increment calculation using quaternion multiplication.

| | Reference | Codec A | Codec B |
|---|---:|---:|---:|
| \(a\) | 0.20 | 0.25 | 0.25 |
| \(b\) | 0.20 | 0.25 | 0.10 |
| Cumulative component error after each loop | — | 0 | 0 |
| Mean squared increment-vector error | — | **0.00250** | 0.00625 |
| Mean squared geodesic trajectory error | — | 0.04590 | **0.02487** |
| Final orientation error, radians | — | 0.3580 | **0.2407** |

The less accurate increment reconstruction reduces mean squared trajectory error by approximately **45.8%**.

This verifies a logical failure of componentwise cancellation. The sequence is solely a mathematical witness. The empirical experiment uses real WISDM recordings.

---

## 2.3 Proposed Layer-1 coder

### Closed-loop group error feedback

Use the same fixed scalar reconstruction alphabet as the classical comparator.

For each sample, construct the eight combinations of adjacent quantization levels surrounding the source vector. Score their recursive consequences.

\[
\widehat x_t=
\arg\min_{q\in\mathcal C_t}
d_{\mathrm{SO}(3)}
\left(
I,
\exp(-[q]_\times)E_{t-1}U_t
\right)^2.
\]

Here \(d_{\mathrm{SO}(3)}\) is the principal geodesic angle.

At full rate, each increment is encoded by three four-bit indices. No orientation descriptor is transmitted.

Use a secondary version that jointly searches candidate sequences across the current block, with a fixed beam width of eight.

The receiver receives only increments and performs the same recursive integration as the reference system.

For packet-loss conditions, the encoder cannot assume perfect synchronization. Use a small ensemble of possible receiver states propagated under the specified erasure distribution. Compare this against periodic absolute-orientation refresh coding, with all refresh bytes charged.

The clean condition remains primary because it isolates noncommutative accumulation from channel desynchronization.

---

## 2.4 Competing explanations

**H1 — Noncommutative error transport.**  
Orientation-aware feedback corrects residuals in the appropriate current frame. The gain should concentrate in genuine multi-axis movement.

**H2 — Generic closed-loop bias correction.**  
Any well-tuned error-feedback quantizer, including an additive one, would achieve approximately the same benefit. The explicit rotation-group calculation contributes little at the observed sampling interval.

H2 is particularly credible because real 20 Hz increments may be small.

---

## 2.5 Decisive single-variable intervention

Use identical candidate increments, alphabets, beam width, arithmetic precision and channel traces.

Maintain both states throughout both arms.

\[
s_t=s_{t-1}+x_t-\widehat x_t
\]

and

\[
E_t=\widehat U_t^{-1}E_{t-1}U_t.
\]

For every candidate compute both scores

\[
J_{\mathrm{flat}}(q)=\|s_{t-1}+x_t-q\|^2,
\]

\[
J_{\mathrm{group}}(q)=
d_{\mathrm{SO}(3)}
\left(I,\exp(-[q]_\times)E_{t-1}U_t\right)^2.
\]

Change only the score selecting the transmitted candidate.

All arithmetic is executed in both arms, including the unused score.

Preregister a motion statistic for each recording,

\[
A=
\frac{\sum_t\|x_t\times x_{t-1}\|}
{\sum_t\|x_t\|\|x_{t-1}\|+\epsilon}.
\]

Under H1, the improvement of group-aware selection over additive feedback should increase with changing-axis motion after controlling for total angular energy.

As a negative control, evaluate single-axis projections of the same real recordings. With a common one-axis representation and consistent angle handling, the group-specific advantage should collapse.

---

## 2.6 Deadliest baselines and preregistered KILL criteria

### Specialized competitors

1. Componentwise sigma-delta and cumulative quantization with optimized shifts.
2. DPCM/Rice of angular velocities and angular increments.
3. Direct quantization of orientation trajectories using three-parameter local charts.
4. Quaternion DPCM with tangent-space residual quantization and normalized reconstruction.
5. Smallest-three quaternion coding with charged omitted-component identifiers.
6. Periodic absolute quaternion anchors with interpolated intermediate orientations.
7. DCT/KLT coding of increments with RS and optimized refresh schedules.
8. Lie-algebra residual VQ with a charged codebook.
9. Short-horizon geodesic beam search.

**The most dangerous competitor is direct tangent-space quaternion DPCM.** It may be algebraically equivalent to the proposed feedback rule under corresponding codebooks. Such equivalence would terminate any claim that a fundamentally new codec was discovered.

### Exact KILL criteria

Kill the **anomaly claim** unless the \(C_0\) method demonstrates

- At least **10% worse** increment-vector MSE than the matched reconstruction-optimized coder.
- At least **15% better** mean squared geodesic trajectory error.
- A statistically significant paired participant-level improvement.

Kill the **noncommutativity explanation** if any of the following holds.

- Group-aware feedback improves execution by less than 5% relative to optimized additive feedback.
- The single-axis negative control retains more than half of the measured group advantage.
- The apparent advantage disappears after matching angular energy and clipping incidence.

Kill the **coding claim** if direct quaternion coding, state DPCM, residual VQ or another admissible \(C_0\) baseline comes within 3% of the proposed result.

Report fixed-horizon terminal drift at 1.6, 6.4 and 25.6 seconds separately. A terminal-only reversal with worse full-trajectory error fails the primary endpoint.

---

## 2.7 Dataset and feasibility

- Select 24 eligible participants, with eight for calibration and 16 for evaluation.
- Use three predetermined activity categories covering different motion intensities.
- Retain 512 contiguous valid samples per activity.
- Respect activity boundaries and timestamp discontinuities.
- Verify gyro units and timestamp scaling from the public metadata before execution.
- Restart reference and reconstructed orientations at the same recording boundaries.

This yields at most 36,864 three-axis observations.

Use batched quaternion products and candidate scoring in Torch. Verify numerical correctness against SciPy on a small development subset. The candidate codebook is tiny, and training is unnecessary for the primary intervention.

**Estimated compute:** 3–6 CPU-minutes or 2–5 A800 GPU-minutes for the main comparison. Reserve additional GPU time for learned and short-horizon controls.

**Scientific risk:** the analytical effect is indisputable, but ordinary human motion may generate insufficient noncommutativity at 20 Hz to matter after strong classical feedback. That possibility is central to the experiment.

---

# Proposal 3 — A predictive mask codec can preserve pixels while destroying connectivity

## 3.1 Intuition overturned and three-minute scientific question

> Under an identical packet-erasure trace, can an encoder deliberately sacrifice clean-channel pixel fidelity to restart predictive state at selected scanlines and preserve thousands more downstream connectivity decisions than stronger conventional FEC?

Consider a remote system transmitting binary segmentation masks to a receiver that performs connected-component labeling, region extraction and connectivity queries.

The source encoder exploits similarity between consecutive scanlines. A lost reference can propagate through subsequent correctly received predictive strips. A small persistent discrepancy can remove a narrow bridge or create a false connection between large regions.

The candidate solution allocates source bits to strategically chosen independent refreshes.

### Contract

| Item | Specification |
|---|---|
| Dataset | COCO 2017 training annotations, development-eligible images only |
| Source | Binary union of non-crowd instance masks |
| Raster | Fixed \(128\times128\) |
| Block | Eight consecutive scanlines |
| Blocks per image | 16 |
| Packet payload | \(P=12\) bytes |
| Wire cap | **56 bytes/strip, 896 bytes/image** |
| Primary channel | Burst erasure |
| Receiver | Predictive decoder followed by four-connected region labeling |
| Causality | Raster-order \(C_0\), plus 8- and 16-row lookahead controls |

The [COCO mask API](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/mask.py) supports decoding, merging and run-length representation of instance masks. The annotations are available through the [official COCO download resources](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm).

Use annotation data only. Downloading the image collection is unnecessary.

---

## 3.2 Verified mathematical mechanism

This proposal combines two distinct phenomena.

### Mechanism A — Exact predictive-state error persistence

For a binary row \(r_t\), consider a lossless XOR predictor

\[
d_t=r_t\oplus r_{t-1}.
\]

After receiving a predictive residual, the decoder executes

\[
\widehat r_t=d_t\oplus\widehat r_{t-1}.
\]

Define the binary error image row

\[
e_t=r_t\oplus\widehat r_t.
\]

Then

\[
\begin{aligned}
e_t
&=r_t\oplus d_t\oplus\widehat r_{t-1}\\
&=r_{t-1}\oplus\widehat r_{t-1}\\
&=e_{t-1}.
\end{aligned}
\]

Consequently, an error pattern survives **every correctly received predictive update** until an independent reference repairs it.

The same identity applies relative to the encoder's intended reconstructed rows when those rows are lossy and predictive residuals encode their exact XOR differences.

An independently encoded row makes \(e_t=0\) when successfully received.

### Mechanism B — Connectivity loss is nonlocal

For an image mask \(M\), define

\[
C_M(u,v)=
\mathbf 1\{u,v\text{ are foreground and connected}\}.
\]

If losing one bridge pixel separates components containing \(a\) and \(b\) remaining pixels, at least \(2ab\) ordered connectivity answers change.

A single pixel can therefore cause quadratically many query errors.

Use [SciPy's connected-component labeling implementation](https://docs.scipy.org/doc/scipy-1.15.3/reference/generated/scipy.ndimage.label.html) with an explicitly specified four-neighbor structuring element.

### Verified reversal

I checked two 32-pixel rectangles connected by one bridge pixel using an explicit graph traversal.

| Reconstruction | Incorrect pixels | Incorrect ordered connectivity answers |
|---|---:|---:|
| Delete the bridge | **1** | 2,177 |
| Delete two peripheral pixels | 2 | **256** |

The lower-Hamming-error reconstruction causes approximately **8.5 times** as many incorrect connectivity answers.

This verifies sensitivity to pixel location. Whether COCO contains enough practically important examples remains an empirical question.

---

## 3.3 Proposed Layer-1 coder

### Risk-aware independent refresh

Each strip has two predictive-reference modes.

- **I-mode:** encode the initial row independently.
- **P-mode:** encode its difference from the encoder's preceding reconstructed row.

Within a strip, encode subsequent row XOR differences. Use Rice-coded zero runs with explicit bounded fallback profiles.

A one-byte strip payload header contains

| Field | Bits |
|---|---:|
| I/P reference choice | 1 |
| Horizontal resolution profile | 2 |
| Vertical resolution profile | 2 |
| Raw or run-length representation | 1 |
| Rice parameter | 2 |
| **Total** | **8** |

An independent raw \(32\times2\) coarse strip requires eight data bytes and one mode byte. It fits even the \(k=1\) source capacity of 12 bytes.

The reduced representations are deterministically upsampled. Their actual reconstructed masks define the predictor state.

For candidate \(c\), estimate

\[
J(c)=
\mathbb E_{\mathcal E}
\left[
L_{\mathrm{conn}}^{\mathrm{prefix}}(c,\mathcal E)
\right]
+\lambda D_{\mathrm{pixel}}^{\mathrm{prefix}}(c).
\]

The expectation uses a fixed small ensemble of encoder-side simulated channel histories, independent from evaluation traces.

Maintain the prefix's connected-component frontier and component sizes. A change joining or separating components of sizes \(a,b\) receives a penalty proportional to \(2ab\).

The encoder knows only the current and preceding strips in the primary condition.

There is no transmitted connectivity descriptor. Connectivity is always derived from one decoded binary raster.

### Efficient exact execution metric

Let \(n_i\) and \(\widehat n_j\) denote foreground component sizes in reference and reconstructed masks. Let \(n_{ij}\) be their intersection size.

The exact number of disagreeing ordered connectivity pairs is

\[
D_{\mathrm{conn}}=
\sum_i n_i^2+
\sum_j\widehat n_j^2-
2\sum_{ij} n_{ij}^2.
\]

This follows by counting the symmetric difference between the reference and reconstructed connectivity relations.

The metric can be computed from component-label contingency counts in linear raster time. It avoids enumerating approximately 268 million ordered pixel pairs per image.

Normalize by the reference foreground-pair count, with a predefined denominator floor. Include empty and simple masks in the reported population.

---

## 3.4 Competing explanations

**H1 — Propagating reference-state errors.**  
The structural benefit comes from interrupting long-lived prediction errors before those errors alter large connected regions.

**H2 — Ordinary unequal protection or better spatial quantization.**  
The gain comes from protecting important pixels or spending bits on independently coded strips. Predictive-state synchronization itself contributes little.

---

## 3.5 Decisive single-variable intervention

Construct a paired intervention using strips for which both I-mode and P-mode can encode the **identical intended reconstructed raster** under the same \(k\) and byte cap.

Freeze the following across arms.

- Intended quantized scanlines.
- Payload size and RS allocation.
- Compression algorithm and candidate set.
- Channel trace.
- Subsequent intended reconstructed references.
- Concealment rule.
- Computation budget.

Execute both encoders and decoders in both arms. Change only whether an eligible strip uses its independent or predictive representation.

Replay the same upstream erasure and subsequent successful packets.

On clean reception, the intended reconstructions must be bit-identical. After desynchronization, I-mode should truncate the error chain.

Measure the error surviving in correctly received strips downstream of the original erased strip.

This intervention directly separates reference-state propagation from altered spatial reconstruction and parity.

A second placement control holds the number of I-mode strips fixed and compares risk-aware placement against uniform placement, restricted to mutually feasible modes.

---

## 3.6 Deadliest baselines and preregistered KILL criteria

### Specialized competitors

1. Independent-strip exact RLE and packed binary coding.
2. COCO-style run-length coding with bounded lossy fallback.
3. XOR prediction with periodic restart every 1, 2, 4 or 8 strips.
4. Greedy independent refresh whenever it fits without reducing clean reconstruction quality.
5. Direct connected-component run representation and entropy-coded contour coordinates.
6. Topology-preserving morphology followed by ordinary entropy coding.
7. DCT/KLT thresholded-mask coding with RS.
8. Independent low-resolution base layers with separately protected enhancement layers.
9. Descriptor-free unequal protection of initial rows and residuals.
10. Task-trained binary-mask VQ with the identical decoder output contract.

Search all four RS information dimensions. Permit the conventional coder to spend the entire refresh budget on ordinary protection.

Direct component coders may answer the connectivity workload through component membership representations. They must reconstruct a consistent membership map that supports arbitrary queried pixel pairs.

### Exact KILL criteria

Kill the **anomaly claim** unless, under the paired burst channel, the proposed coder produces

- At least **5% worse** clean-channel pixel Hamming distortion than the reconstruction-optimized predictive competitor.
- At least **15% better** burst-channel normalized connectivity loss.
- A significant paired image-level improvement.

For the stronger delivered-fidelity reversal, separately require worse received-image Hamming distortion on the same channel traces. If this condition fails, describe the finding strictly as a clean-fidelity versus execution-resilience trade-off.

Kill the **state-propagation explanation** if

- The identical-raster reference intervention reduces downstream surviving error by less than 25%.
- The intervention explains less than half the observed connectivity advantage.
- Fewer than 20% of evaluated images contain a feasible, informative paired intervention.

Kill the **coding claim** if greedy refresh, periodic restarts, direct component coding or the strongest unrestricted parity/unequal-protection baseline falls within 5% of the proposed loss.

Also reject any explanation based on connectivity if improvements vanish when conditioning on delivered pixel-error counts.

---

## 3.7 Dataset and feasibility

- Select 96 eligible COCO training images deterministically by image ID ordering after a fixed permutation.
- Use 24 images for calibration and 72 for evaluation.
- Decode non-crowd masks, union them and rasterize at the fixed resolution.
- Use one image as the independent unit.
- Do not select images by observed bridge susceptibility or successful intervention outcomes.
- Cache decoded strip candidates and loss-free references across channel replays.
- Evaluate the complete image metric using component contingency counts.
- Use incremental frontier calculations during encoder search, with full connected-component labeling as the final independent audit.

The primary evaluation contains 1,152 evaluated strips per codec before channel replay. Mask arrays are small enough for efficient CPU processing.

**Estimated compute:** 7–10 CPU-minutes for the main comparison with cached candidates and vectorized channel replay. Optional learned controls can use the A800.

**Scientific risk:** inexpensive independent strip coding and conventional periodic refresh may already remove essentially all meaningful propagation. The deliberately strong baseline battery makes this a useful negative result if encountered.

---

# 4. Resource allocation and execution gates

The following is a proposed combined budget for all three development experiments. It is an engineering estimate, not a measured runtime.

| Workload | CPU-minutes | A800 GPU-minutes |
|---|---:|---:|
| Dataset parsing, eligibility checks and reference preparation | 3 | 0 |
| Gowalla SQL and classical codec comparisons | 6 | 5 |
| WISDM rotation calculations and controls | 3 | 9 |
| COCO mask coding and connectivity tests | 8 | 9 |
| Learned competitors across all three tasks | 1 | 13 |
| Bootstrap, verification and contingency | 3 | 5 |
| **Total planned** | **24** | **41** |
| **Hard ceiling** | **25** | **45** |

Use a short calibration-only timing pass before the full runs. Batch candidate scoring on the GPU if the CPU extrapolation exceeds its allocation.

If the mandatory competitor battery cannot complete within the cap, the corresponding coding claim remains unresolved. Do not omit the most dangerous classical baselines to preserve a positive result.

The supplied workspace was empty, and the available shell's default Python environment lacked NumPy. The estimates assume the specified experimental environment with Torch, SciPy and sklearn. Dataset transfer time and eligibility-manifest availability remain unverified.

---

# 5. Final adversarial assessment

| Criterion | SQL sessionization | Rotation integration | Predictive mask connectivity |
|---|---|---|---|
| Exact analytical reversal verified | Yes | Yes | Yes |
| Genuine history-dependent execution | Yes | Yes | Yes |
| Full output resistant to cheap label coding | Yes | Yes | Yes |
| Zero-lookahead mechanism isolatable | Strong | Strong | Strong |
| Risk from sufficient-statistic coding | High | Very high | High |
| Risk from stronger ordinary parity | Moderate | Low on primary channel | Very high |
| Most dangerous alternative explanation | Gap magnitude | Ordinary error feedback | Periodic refresh |
| Development priority | **1** | **2** | **3** |

## Panel recommendation

**Advance Proposal 1 first.** Its exact integrated-query identity makes the evaluation unusually clean, and direct sufficient-statistic competition is straightforward to implement and audit.

Retain Proposal 2 as the strongest mathematical challenge to cumulative quantization. Its value depends on whether noncommutativity remains measurable after optimized quaternion DPCM.

Retain Proposal 3 as the strongest channel-resilience challenge. Its identical-raster reference intervention is particularly valuable because it can isolate synchronization damage without changing clean reconstruction, representation capacity or parity.

The overarching finding worth pursuing is that **receiver execution can assign radically different consequences to equal-sized reconstruction errors**. The three proposals test that principle through query multiplicity, noncommutative recursion and persistent predictive-state corruption, respectively. Each can survive or fail independently.