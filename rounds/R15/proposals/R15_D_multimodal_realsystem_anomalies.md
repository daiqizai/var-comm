# Round 15 · Panel D — Cross-domain real-system anomalies

**Cycle 4 · Round 3 | Layer 1 + Layer 2 | Read-only ideation**

I recommend screening three anomalies involving different failure mechanisms in executable database streams, physiological waveforms, and stereo-derived geometry.

| Priority | Proposal | Intuition under attack | Sharpest predicted anomaly | Screening budget |
|---|---|---|---|---|
| **D15-1** | SQL replication with receiver-state-assisted parity | The most reliably delivered update produces the most accurate database | A less reliable absolute update overtakes a more reliable increment after six visits | 7 CPU-min |
| **D15-2** | Source-aware parity for two-channel ECG | All equivalent MDS codes behave equivalently under packet loss | Changing only the parity equation changes waveform quality despite identical exact-recovery probabilities | 12 GPU-min + 7 CPU-min |
| **D15-3** | Partial refinement of stereo geometry | Receiving additional correct depth information improves geometry | Five received packets can produce worse surface slopes than deliberately ignoring their refinement bits | 10 GPU-min + 9 CPU-min |

**Combined planned screening ceiling: 22 GPU-minutes and 23 CPU-minutes.** Data transfer is excluded from compute time. No model downloads or specialist signal-processing packages are required.

The datasets and relevant formats were checked against public documentation. The algebraic checks below were performed in memory. All real-data performance predictions remain prospective.

---

## Common hostile-audit protocol

These rules apply to all three proposals.

### Wire and channel accounting

- Every packet carries a charged four-byte header containing a 24-bit block or call ordinal and an eight-bit shard index. All experiments fit within this ordinal range.
- Fixed-length packets, including padding. No free per-block statistics, adaptive codebooks, masks, dictionaries, or retransmissions.
- An erased packet reveals only its absence in a predefined transmission schedule. No ACKs, feedback, or future-dependent channel adaptation.
- Preregister independent erasure probabilities \(p\in\{0.05,0.15,0.25,0.35\}\). Add matched-mean burst losses with stationary mean burst length three packets.
- Use identical realized packet masks across methods and interventions. Evaluate all possible within-block masks when affordable.
- Compile-time constants and pretrained DEV-fit parameters are equally available to every method. Any source-dependent parameter must be transmitted.

### Baseline suite required before declaring a win

| Baseline | Mandatory implementation |
|---|---|
| Shifted-SQ | Scalar quantization with offsets \(0,\frac14,\frac12,\frac34\) of a step, including applicable nonuniform and predictive variants |
| Pack-Opt | Bit-tight packing, alternative field orders, interleaving, prediction, and restartable entropy coding with charged lengths |
| Any-\(k\) | Bijective any-\(k\) constructions, including alternative systematic bases and source-symbol relabelings |
| GF-RS | GF(256) RS for every feasible \(k\), retuning source rate to the exact cap |
| DescFree-RS | Allocate all available payload to primary data and its strongest tuned parity allocation |
| DescFree-UEP | Allocate all available payload to primary-data layers with tuned unequal protection |
| Learned | A small, compute-matched learned source decoder or predictor trained exclusively on DEV-fit units |

A compressed source that overflows its allocation must fall back to an explicitly encoded valid representation. No dropping difficult blocks.

### Statistical decision rule

Use disjoint DEV-fit and DEV-screen groups. Select hyperparameters on DEV-fit, freeze them, then evaluate the held-out DEV-screen groups once.

Report paired differences using 2,000 independent-unit bootstrap replicates. Average channel repetitions within each independent unit before bootstrapping.

A proposal survives only if it passes its mechanism test **and** its practical baseline test. An interesting algebraic result alone does not qualify as a successful real-system counterexample.

---

# D15-1 · The unreliable SQL snapshot that heals a database

**Modality:** Executable database updates and materialized-view maintenance  
**Priority:** Highest

### 1. Intuition overturned and three-minute scientific question

Database replication generally favors compact incremental updates because they leave more room for parity. However, a missing increment can permanently corrupt an aggregate, while a later absolute update can repair accumulated damage.

**Question:** At what revisit frequency does sending a larger, less reliably decoded state update become preferable to transmitting a maximally protected incremental update? Can the receiver's existing database recover the best properties of both?

This is particularly interesting because the sender cannot observe which earlier transactions arrived.

### Exact executable task

Use real Gowalla check-ins, separately ordered chronologically for each user. Maintain a SQLite materialized table equivalent to:

```sql
CREATE TABLE visits (
    venue INTEGER PRIMARY KEY,
    visit_count INTEGER NOT NULL,
    first_minute INTEGER NOT NULL,
    last_minute INTEGER NOT NULL
);
```

The source executes the equivalent of an incremental `INSERT ... ON CONFLICT DO UPDATE` for every check-in.

After each call, evaluate the full ordered outputs of four queries:

1. Complete venue table with counts and timestamps.
2. Most frequently visited venues with deterministic tie-breaking.
3. All revisited venues and their elapsed visit spans.
4. Grouped activity statistics by first-visit month.

The primary score is the fraction of exact table rows across all prefixes, using the union of source and receiver keys as denominator. Also report full-query exact-match frequency, count error, and false-row insertion rate.

This is a many-row, evolving database workload. Transmitting a categorical answer cannot solve it.

### Exact wire contract

One user session contains 96 consecutive calls. Its identity and call ordinal are fixed by the session schedule.

| Field | Increment | Absolute snapshot |
|---|---:|---:|
| Venue ID | 23 bits | 23 bits |
| Current minute | 20 bits | 20 bits |
| First minute | — | 20 bits |
| Visit count | — | 7 bits |
| Total | 43 bits | 70 bits |
| Packed size | 6 bytes | 9 bytes |
| Protection | RS(4,2) | RS(4,3) |

Each call receives four packets carrying three payload bytes and four header bytes each.

\[
\boxed{B_{\rm wire}=4(3+4)=28\text{ bytes/call}}
\]

Use minutes relative to January 1, 2009. Validate the field bounds before screening. The 96-call horizon guarantees seven count bits suffice.

Only the current and preceding calls are available when encoding. The receiver must finalize the current query outputs before the next call begins. Previously scored outputs cannot be revised.

### 2. Verified mathematical phase boundary

Let \(q_k\) denote the probability of receiving at least \(k\) out of four packets.

\[
q_2=1-p^4-4(1-p)p^3
\]

\[
q_3=(1-p)^4+4p(1-p)^3.
\]

Consider one venue after its \(m\)-th visit. For independently erased calls and conventional all-or-nothing decoding:

- An increment-only receiver has the correct count precisely when all \(m\) operations were recovered.
- A snapshot-only receiver has the correct row whenever the latest snapshot was recovered.

Consequently,

\[
P_{\rm inc}(m)=q_2^m,\qquad P_{\rm abs}(m)=q_3.
\]

The absolute update wins when

\[
\boxed{m>\frac{\log q_3}{\log q_2}}.
\]

At \(p=0.25\),

\[
q_2=0.94921875,\qquad q_3=0.73828125.
\]

The crossing occurs at \(m=5.8222\).

| Visit number | Exact increment row | Exact snapshot row |
|---:|---:|---:|
| 1 | 94.92% | 73.83% |
| 3 | 85.53% | 73.83% |
| 5 | 77.06% | 73.83% |
| **6** | **73.15%** | **73.83%** |
| 10 | 59.38% | 73.83% |

**Proved result:** A roughly 21-percentage-point advantage in immediate decoding reliability reverses after six visits.

This proof concerns the two specified conventional decoders. It does not establish superiority over optimized compression, partial decoding, or temporal codes.

### Proposed Layer 1+2 mechanism

Encode each absolute update as three 24-bit words:

\[
\begin{aligned}
A&=(\text{venue},0),\\
B&=(\text{last minute},\text{low four count bits}),\\
C&=(\text{first minute}\oplus\text{last minute},
       \text{high three count bits},0).
\end{aligned}
\]

Encode count minus one so that a first visit has zero count fields.

Transmit the four bytewise GF(256) evaluations

\[
Y_s=A+sB+s^2C,\qquad s\in\{1,2,3,4\}.
\]

Any three evaluations recover the absolute row.

With exactly two received packets, use database-aware list decoding:

- For a first visit, \(C=0\). Solve for \(A,B\) and validate the count fields.
- For each previously known venue, substitute its candidate \(A\), solve for \(B,C\), and verify the stored first-visit timestamp, count bounds, and chronological consistency.
- Commit only a uniquely consistent candidate. Ambiguous cases remain uncommitted.

The two-packet linear system for a known \(A\) has determinant

\[
st^2-ts^2=st(t-s)\ne0
\]

for every pair of distinct nonzero evaluation points.

I checked all six surviving packet pairs over GF(256).

**Important limitation:** Invertibility conditional on the correct key does not guarantee unique identification of that key. Unknown previously missed venues can also produce spurious candidates. Those failures must be measured.

Under an idealized collision-free decoder with reliable first-visit identification, a repeat visit has exact-row probability

\[
P_{\rm ideal}(m)=
q_3+(q_2-q_3)
\left[1-(1-q_2)(1-q_3)^{m-2}\right],
\quad m\ge2.
\]

At \(p=0.25\), this gives approximately 94.6% at visit three and 94.9% at visit six. This is a conditional analytical benchmark, not a measured result.

### 3. Competing explanations

**H1 — Receiver-state information changes the effective erasure threshold.**  
The receiver's genuine key and first-visit history constrain the missing symbols sufficiently to recover many nominally undecodable snapshots.

**H2 — Ordinary packing and revisit redundancy explain the effect.**  
Timestamp differences, short venue dictionary indices, modulo counters, or conventional causal streaming parity achieve the same recovery without database-aware list decoding.

### 4. Decisive single-variable intervention

Keep every transmitted byte and received packet identical.

At the list decoder, replace the association between known venue IDs and stored first-visit minutes with a seeded permutation among existing venues. Preserve the number of entries, marginal timestamp distribution, candidate enumeration order, and linear-system solve count.

Use identical archived receiver states for the paired per-call diagnostic so subsequent interventions cannot compound earlier divergence.

The only changed variable is whether the candidate key has the correct associated historical state.

H1 predicts a sharp loss of correct two-packet recovery. H2 predicts little additional benefit from the genuine association once conventional baselines are strong.

### 5. Deadliest baselines and KILL criteria

The strongest adversaries are:

- Packed incremental records with a five-bit cumulative count residue using the otherwise spare bits.
- Shared causal venue dictionaries with full-ID escape codes.
- Adaptive timestamp differences with periodic absolute restarts.
- Absolute first-visit timestamps followed by protected differential updates.
- Causal sliding-window GF(256) parity over previous updates, subject to the same immediate scoring deadline.
- A learned causal venue predictor restricted to previously observed session state.
- Fully optimized source-aware RS decoding of the alternative packed representations.

Causal streaming codes are an established competing family and must be included. See [Badr et al., Streaming Codes for Channels with Burst and Isolated Erasures](https://arxiv.org/abs/1208.0072).

**Preregistered KILL criteria**

Kill the proposal if any condition holds:

1. Fewer than 300 DEV-screen calls involve a sixth or later venue visit.
2. Correct first-visit associations improve exactly-two-packet recovery by less than 15 percentage points over the permutation intervention.
3. False committed rows exceed 0.2% of calls.
4. At \(p=0.25\), the proposed method improves mean exact-row accuracy by less than 3 percentage points over the strongest causal baseline, or its paired 95% lower confidence bound is nonpositive.
5. The advantage disappears against optimized modulo-counter packing or causal streaming parity.
6. Full-query exact-match accuracy deteriorates by more than one percentage point.

### 6. Dataset and feasibility

[Stanford SNAP Gowalla](https://snap.stanford.edu/data/loc-gowalla.html) provides approximately 6.44 million timestamped check-ins from 2009–2010.

- **Independent unit:** User.
- **DEV-fit:** 32 eligible users.
- **DEV-screen:** 96 different eligible users.
- **Selection:** Deterministic user hashing, requiring at least 96 check-ins, without selecting on revisit frequency.
- **Channel repetitions:** Eight paired traces per condition.
- **Stack:** `gzip`, NumPy, Python `sqlite3`, in-memory GF lookup tables.
- **Budget:** Seven CPU-minutes, with vectorized candidate solving and SQLite cross-checks against incremental query evaluation.

**Why prioritize it:** This proposal has a known crossover, a concrete causal coding construction, and a stringent alternative explanation that could genuinely eliminate the research direction.

---

# D15-2 · A parity packet that destroys the physiological signal

**Modality:** Two-channel physiological time series  
**Priority:** Second

### 1. Intuition overturned and three-minute scientific question

MDS code selection typically emphasizes guaranteed reconstruction from any \(k\) packets. For correlated sources, different equations can preserve radically different information below that threshold.

**Question:** Can changing only the GF(256) parity coefficient improve reconstruction of complete ECG waveforms, while leaving the source encoder, wire bytes, and exact-recovery probability unchanged?

The scientific target is the interaction between source correlation and algebraic erasure coding.

### Exact source and wire contract

Use windows of 256 consecutive ECG samples from each of two channels at 360 Hz, approximately 711 milliseconds per block.

For each channel, divide each eight-sample segment into two interleaved four-sample vectors:

\[
a=(x_0,x_2,x_4,x_6),\qquad
b=(x_1,x_3,x_5,x_7).
\]

Quantize both using the same 256-entry four-dimensional vector quantizer trained on DEV-fit subjects.

Each window produces 64 pairs of one-byte indices \((A_i,B_i)\).

Transmit three 64-byte payloads:

\[
P_1=A,\qquad P_2=B,\qquad
P_3=A+cB.
\]

All arithmetic in the parity equation is over GF(256), with \(c\ne0\).

\[
\boxed{B_{\rm wire}=3(64+4)=204\text{ bytes/window}}
\]

This represents three primary payload bits per original scalar sample, including parity.

No beat annotations, R-peak positions, waveform summaries, per-window normalization parameters, or additional descriptors are transmitted.

The decoder reconstructs both complete continuous waveforms. It has access only to the current completed window and previous reconstructed windows.

### 2. Verified mathematical derivation

For every nonzero \(c\), the generator matrix

\[
G_c=
\begin{bmatrix}
1&0\\
0&1\\
1&c
\end{bmatrix}
\]

has nonzero determinants for all two-row submatrices.

Thus every choice has identical any-two-packet recovery:

\[
P_{\rm exact}=(1-p)^3+3p(1-p)^2.
\]

Now consider the correlated-source limit \(A=B\).

For conventional XOR parity,

\[
P_3=A+A=0.
\]

A parity-only receiver has no information about the shared index.

For \(c\ne0,1\),

\[
P_3=(1+c)A,
\]

and multiplication by \(1+c\) is bijective. The parity-only receiver can recover the complete common index.

I verified the permutation property of all 255 nonzero GF(256) multipliers.

This yields an exact counterexample to the intuition that equivalent MDS guarantees imply equivalent reconstruction utility.

Real ECG vectors are approximately correlated, so the size of the real effect remains empirical.

#### Exact expected-distortion identity

Let \(D_{\rm parity}(c)\) be expected waveform distortion when only the parity packet survives. Hold the systematic-only, zero-packet, and any-two-packet decoders fixed.

Then

\[
\boxed{
D(1)-D(c)=p^2(1-p)
\left[D_{\rm parity}(1)-D_{\rm parity}(c)\right].
}
\]

The factor \(p^2(1-p)\) is exactly the probability that only packet three survives.

At \(p=0.25\), that event occurs with probability 4.6875%.

This identity constrains the maximum credible gain. A large improvement in other mask classes would indicate a confound.

#### The compression-plus-repetition challenge

Let \(D_2\) be the distortion with at least two packets, \(D_1\) the average single-packet distortion, and \(D_R\) the distortion of a more aggressively compressed waveform repeated three times.

Assuming identical total-loss concealment, the proposed code beats repetition precisely when

\[
(1-p)^2(1+2p)(D_R-D_2)
>
3p^2(1-p)(D_1-D_R).
\]

The equation determines the phase boundary after measuring the three distortions on DEV-fit.

A coefficient-induced gain that remains consistently inferior to simple compressed repetition fails the practical contribution test.

### Proposed Layer 1+2 mechanism

Start with the best nonzero GF coefficient found on DEV-fit.

Then construct an optional nonlinear parity table

\[
P_3=L(A,B)
\]

where \(L\) is a Latin square. Every row and column must be a permutation, preserving exact recovery from either systematic packet plus parity.

Optimize the table through a fixed number of valid \(2\times2\) Latin-square trades to minimize empirical parity-only waveform distortion.

The parity-only decoder uses a 256-entry conditional reconstruction table estimated from DEV-fit vectors.

This is a source-matched multiple-description coding experiment. [Goyal's overview of multiple-description coding](https://www.vivekgoyal.org/documents/Goyal_SigProcMag2001_MD.pdf) establishes the relevant classical precedent. The novelty claim must survive direct comparison with those constructions.

### 3. Competing explanations

**H1 — Parity algebra destroys common-mode information.**  
Adjacent physiological samples generate correlated quantizer indices. Algebraically different parity equations preserve different amounts of useful waveform information.

**H2 — The apparent discovery is a bad index assignment.**  
A conventional coefficient change, symbol permutation, predictive packing, or optimized scalar multiple-description codec captures the entire gain.

### 4. Decisive single-variable intervention

Choose two parity tables:

- \(L_{\rm XOR}(A,B)=A+B\).
- \(L_{\rm GF}(A,B)=A+c^\star B\), with \(c^\star\) selected on DEV-fit.

Implement both through equally sized \(256\times256\) lookup tables. Give each the same conditional decoder architecture, training sample count, and optimization budget.

Freeze the source quantizer, all other decoder branches, waveform windows, packet lengths, and erasure masks.

Only the parity mapping changes.

The decisive signature is a distortion difference concentrated entirely in the parity-only mask, with identical reconstruction in every other mask class.

A second diagnostic stratifies windows by their precomputed fraction of identical adjacent-vector indices. H1 predicts increasing benefit as this fraction grows.

### 5. Deadliest baselines and KILL criteria

**Classical adversaries**

- Exhaustive sweep of all 255 nonzero GF(256) coefficients.
- XOR with alternative quantizer-index permutations, Gray coding, and optimized index assignments.
- Shifted uniform and μ-law quantization.
- DPCM with restartable Rice coding.
- Haar and DCT coding with optimized bit allocation.
- Interleaved samples with cubic interpolation or autoregressive concealment.
- Balanced multiple-description scalar and vector quantization.
- RS(3,1), RS(3,2), and RS(3,3), each with its own optimized source rate.
- DescFree-UEP allocating stronger protection to low-frequency or high-energy coefficients.

**Modern adversaries**

A small masked temporal convolutional autoencoder and a residual vector quantizer, trained under the same packet-mask distribution. Every transmitted latent index counts against the cap.

**Primary metric**

\[
\mathrm{NMSE}
=
\frac{\sum_{t,\ell}(x_{t,\ell}-\hat x_{t,\ell})^2}
{\sum_{t,\ell}(x_{t,\ell}-\bar x_\ell)^2}.
\]

Aggregate numerator and denominator within each subject before averaging subjects. Also report first-difference NMSE, multiscale spectral error, and the 95th-percentile window error.

**Preregistered KILL criteria**

1. Kill the mechanism if optimized GF parity reduces parity-only NMSE by less than 20% relative to XOR.
2. Kill the causal attribution if any unaltered mask class changes reconstruction beyond numerical tolerance.
3. Kill the nonlinear-code contribution if optimized Latin-square parity fails to improve parity-only NMSE by at least 5% over the best coefficient and index relabeling.
4. Kill the practical method if expected NMSE improves by less than 5% over the strongest same-cap baseline at \(p=0.25\), or the paired confidence bound includes zero improvement.
5. Kill if the 95th-percentile waveform error worsens by more than 3%, even when average NMSE improves.

A successful GF coefficient change accompanied by a failed nonlinear extension would justify an engineering caution about MDS evaluation, with no claim of a new coding family.

### 6. Dataset and feasibility

The [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) contains 48 approximately half-hour, two-channel ECG recordings from 47 subjects, sampled at 360 Hz.

The [WFDB signal format specification](https://physionet.org/physiotools/wag/signal-5.htm) documents format 212, which packs two signed 12-bit samples into three bytes. NumPy can unpack the raw recordings directly.

- **Independent unit:** Subject. Records 201 and 202 share a subject and must remain together.
- **DEV-fit:** 12 subjects.
- **DEV-screen:** 20 different subjects.
- **Sampling:** 128 fixed, nonoverlapping windows per subject, distributed across the recording.
- **Exact evaluation:** Enumerate all eight packet masks.
- **Stack:** NumPy, SciPy FFT, PyTorch.
- **Budget:** Seven CPU-minutes plus 12 A800 GPU-minutes.

No `wfdb`, `torchaudio`, `flac`, `dac`, or `encodec` dependency is necessary.

**Main scientific risk:** A standard GF coefficient or elementary index permutation may absorb nearly the entire effect. That outcome is intentionally included as a hard rejection test.

---

# D15-3 · Correct depth refinements that create false 3D surfaces

**Modality:** Stereo-derived geometry and 3D surface reconstruction  
**Priority:** Third, with the strongest geometric visualization potential

### 1. Intuition overturned and three-minute scientific question

Progressive depth transmission usually prioritizes a robust coarse surface and supplies refinement bits opportunistically.

Each correct refinement reduces the individual point's disparity error. Surface orientation, however, depends on differences between neighboring points. Refining one endpoint of an edge can create an artificial geometric discontinuity.

**Question:** When does accepting additional correct refinement data worsen reconstructed surface slopes, and can changing only packet membership prevent the reversal?

The output is calibrated 3D geometry, including dense surface normals and local plane estimates. RGB image quality is never evaluated.

### Exact source and wire contract

Process nonoverlapping \(32\times32\) disparity tiles from real calibrated stereo measurements.

For every tile:

1. Encode a five-bit coarse disparity index per pixel, reserving one level for invalid measurements.
2. Encode a three-bit refinement selecting one of seven residual corrections, including zero.
3. Protect the coarse layer using RS(8,5).
4. Divide refinement symbols equally among the eight packets.

| Component | Bytes |
|---|---:|
| Coarse disparity source | 640 |
| RS-protected coarse layer | 1,024 |
| Refinement payload | 384 |
| Eight headers | 32 |
| **Total wire** | **1,440** |

Each packet contains 128 coarse-layer coded bytes, 48 refinement bytes, and four header bytes.

\[
\boxed{B_{\rm wire}=8(128+48+4)=1,440\text{ bytes/tile}}
\]

The disparity range is determined from the publicly supplied calibration parameter `ndisp`. No source-derived minimum, maximum, or surface descriptor is free.

Tiles are processed in raster order. Each tile is finalized before the next tile arrives. Decoder concealment can use previously reconstructed tiles.

### 2. Verified mathematical derivation

Consider a graph of valid four-neighbor disparity samples.

Let:

- \(d_i\) be the true disparity.
- \(b_i\) be its coarse reconstruction.
- \(u_i\) be the transmitted refinement.
- \(e_i=b_i-d_i\).
- \(M_i\) indicate whether the packet containing its refinement survived.

The reconstructed disparity is

\[
\hat d_i=b_i+M_i u_i.
\]

The refinement alphabet includes zero, and the encoder selects the closest reconstruction. Therefore,

\[
(e_i+u_i)^2\le e_i^2.
\]

**Every individually accepted refinement is guaranteed to preserve or reduce pointwise squared error.**

Now define surface-slope error

\[
R(M)=
\sum_{(i,j)\in E}
w_{ij}
\left[(e_i-e_j)+M_i u_i-M_j u_j\right]^2.
\]

Let \(R_0\) and \(R_1\) be the errors when no refinements and all refinements are applied.

Define

\[
A=R_0-R_1
\]

and the packet-boundary interaction

\[
C=2\sum_{\substack{(i,j)\in E\\g(i)\ne g(j)}}
w_{ij}u_i u_j,
\]

where \(g(i)\) denotes the refinement packet assigned to point \(i\).

Condition on exactly \(m\) surviving packets, with a uniformly selected subset of eight packets and \(m\ge5\), so the base is fully recoverable.

Then

\[
\mathbb E[M_i]=\frac m8,
\]

and for points in different packets,

\[
\mathbb E[M_iM_j]=\frac{m(m-1)}{56}.
\]

Expanding the squared error gives the exact identity

\[
\boxed{
\mathbb E[R_m]
=
R_0-\frac m8 A+
\frac{m(8-m)}{56}C.
}
\]

I checked the mask coefficients by enumerating all 256 erasure masks.

The partial-refinement reconstruction is worse than deliberately ignoring every refinement precisely when

\[
\boxed{
C>\frac{7A}{8-m}.
}
\]

For \(A>0\):

| Surviving packets | Condition for worse geometry than base-only |
|---:|---:|
| 5 | \(C>\frac73A\) |
| 6 | \(C>\frac72A\) |
| 7 | \(C>7A\) |
| 8 | Impossible when \(A>0\) |

This establishes a sharp phase boundary despite monotonic improvement in pointwise disparity accuracy.

#### Why real surfaces might cross it

On a smooth, approximately fronto-parallel surface, neighboring points can share a coherent coarse quantization error.

Their refinements consequently have similar signs and magnitudes:

\[
u_i u_j>0.
\]

A complete refinement preserves their local slope. A partial refinement can introduce a false step along the packet boundary.

The effect should be strongest in smoothly varying geometry with coarse quantization cells substantially wider than local disparity changes.

Whether actual Middlebury surfaces occupy this regime remains unverified.

### Proposed Layer 1+2 mechanism

Compare three deterministic, equal-cap refinement layouts:

1. **Dispersed:** Cyclic pixel interleaving across all eight packets.
2. **Contiguous:** Eight equal \(8\times16\) spatial regions.
3. **Geometry-aware:** Balanced partitioning of a graph constructed from the already decoded coarse disparity field, favoring neighboring coarse-consistent points in the same packet.

The third layout can be computed identically by sender and receiver from the coarse reconstruction. It requires no extra transmitted partition map.

If a deterministic graph partition cannot be reconstructed from the coarse layer alone, it is inadmissible under this cap.

The receiver additionally tests cell-constrained refinement interpolation using observed neighboring corrections.

### 3. Competing explanations

**H1 — Correlated quantization corrections create a packet-boundary interaction.**  
The excess slope error follows the derived \(C\) term, even with identical per-point refinement probabilities.

**H2 — Ordinary interpolation and spatial packing eliminate the anomaly.**  
The effect is an artifact of a weak independent-pixel decoder. Conventional predictive coding, contiguous packing, or an optimized full-resolution RS codec removes it.

### 4. Decisive single-variable intervention

Swap only the assignment \(g(i)\) of refinement indices to packets.

Hold fixed:

- Coarse reconstructions.
- Refinement values.
- Packet sizes.
- RS generator.
- Received packet IDs.
- Decoder structure and iteration count.
- Number of refinement indices per packet.

Use regular dispersed and contiguous layouts implemented through equally sized lookup permutations.

For both layouts, compute the predicted difference

\[
\mathbb E[R_m^{(a)}-R_m^{(b)}]
=
\frac{m(8-m)}{56}
\left(C_a-C_b\right).
\]

This diagnostic has no fitted coefficient.

Under H1, the observed difference must follow the equation for the direct refinement decoder. The stronger interpolation decoder then tests whether the mechanism remains operationally consequential.

### 5. Deadliest baselines and KILL criteria

**Classical adversaries**

- Shifted scalar depth, inverse-depth, and disparity quantizers.
- Spatially predictive disparity residuals.
- Plane-plus-residual coding with every plane coefficient charged.
- Haar and DCT transform coding.
- Alternative packing of refinement bitplanes.
- Complete primary-disparity RS(8,\(k\)) across feasible source rates.
- Static UEP with optimized coarse/refinement allocations and parity.
- Cell-constrained interpolation, bilateral refinement propagation, and local plane fitting.

**Modern adversaries**

A small masked convolutional geometry decoder trained on DEV-fit disparity tiles, using only received geometry and validity information.

**Metrics**

- Primary: Mean angular error of calibrated 3D surface normals.
- Mechanism: Four-neighbor squared disparity-slope error.
- Secondary: Relative depth RMSE, plane-fit residuals, and false depth-edge frequency.

Recover physical depth using

\[
Z=\frac{bf}{d+d_{\rm offs}},
\]

where \(b\), \(f\), and \(d_{\rm offs}\) come from calibration. Compute normals from back-projected 3D neighborhoods. Report invalid or failed geometry explicitly.

The mathematical identity applies to disparity-slope error. Its transfer to angular normal error is an empirical hypothesis.

**Preregistered KILL criteria**

1. Kill the anomaly if fewer than 15% of eligible smooth DEV-screen tiles satisfy \(A>0\) and \(C>\frac73A\) under dispersed packing.
2. Kill if the observed conditional slope-error difference disagrees with the exact identity beyond \(10^{-5}\) relative numerical tolerance.
3. Kill if five-packet partial refinement fails to worsen mean normal angular error by at least 5% relative to ignoring refinements on the analytically selected tiles.
4. Kill the proposed geometry-aware allocator if ordinary contiguous packing captures at least 90% of its improvement.
5. Kill practical superiority if the proposed method fails to reduce unconditional mean normal angular error by at least 5% against the strongest same-wire baseline at \(p=0.25\).
6. Kill if unconditional relative depth RMSE increases by more than 2%, or the angular-error improvement has a nonpositive paired confidence bound.

All unconditional comparisons include coarse-layer decoding failures. Conditional five-packet results cannot conceal losses elsewhere.

### 6. Dataset and feasibility

The [Middlebury 2014 stereo datasets](https://vision.middlebury.edu/stereo/data/scenes2014/) provide paired views, full-resolution floating-point disparities, calibration files, and additional public scenes.

Use the public perfect-calibration disparity maps as transmitted sensor geometry.

- **Independent unit:** Physical scene. Alternative calibrations, exposures, views, and tiles are grouped within scene.
- **DEV-fit:** Eight additional public scenes.
- **DEV-screen:** The ten public evaluation-training scenes.
- **Held out:** All benchmark test scenes and remaining additional scenes.
- **Sampling:** 64 deterministic spatially stratified tiles per scene.
- **Smooth-tile definition:** At least 95% valid samples and median valid-neighbor disparity difference below one-quarter of the coarse quantization step.
- **Stack:** NumPy PFM reader, SciPy sparse operations, PyTorch batched geometry.
- **Budget:** Nine CPU-minutes plus ten A800 GPU-minutes.

This evaluates real surface geometry without requiring an image reconstruction model or stereo network.

---

# Cross-proposal hostile-audit summary

| Trap | D15-1 SQL | D15-2 ECG | D15-3 Geometry |
|---|---|---|---|
| Elementary classical dominance | Modulo-count packing and temporal RS | Exhaustive GF coefficient and index search | Predictive depth coding and contiguous packing |
| Descriptor opportunity cost | No auxiliary descriptor | No waveform summary | Partition reconstructed from primary coarse data |
| Cheap closed-set answer | Full evolving SQL results | Complete two-channel waveforms | Dense calibrated surfaces |
| Offline shortcut | Immediate per-call execution | Current-window deadline | Raster-order tile deadline |
| Independent unit | User | Subject | Physical scene |
| Analytical signature | Revisit-frequency crossing | Parity-only distortion identity | Packet-boundary interaction term |
| Most likely reason for rejection | Compact causal deltas already suffice | Simple GF relabeling captures all gains | Conventional spatial concealment removes reversal |

## Recommended screening order

1. **D15-1 first.** Run the modulo-counter and causal streaming adversaries immediately. Its six-visit crossover is analytically established, and the real workload determines whether it matters.
2. **D15-2 second.** Exhaust all 255 GF coefficients before training any neural decoder or optimizing a Latin square. The experiment can expose a neglected weakness in standard MDS evaluation even if the nonlinear extension fails.
3. **D15-3 third.** Compute \(A\) and \(C\) directly from raw disparity tiles before developing competing codecs. If the real surfaces rarely cross the derived boundary, terminate the direction early.

**Panel D's preferred contribution is D15-1.** It connects an executable system's persistent state to the effective erasure-decoding threshold, supplies an explicit causal design, and permits a strong falsification experiment without additional wire metadata.

The three proposals establish analytical counterexamples or boundaries under stated assumptions. None yet establishes empirical superiority on real data. No datasets were downloaded, no experiments were run on the source streams, and no repository or filesystem changes were made.