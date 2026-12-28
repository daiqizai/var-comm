# Panel C — Round 14
## Cross-domain mechanisms for real-system Layer-1 semantic communication

I recommend three proposals, targeting three different source representations and three different scientific mechanisms.

| Priority | External source field | Transferred mechanism | Real source | Primary scientific question |
|---|---|---|---|---|
| **C14-1** | Magnetism and hysteresis physics | Preisach memory and selective erasure | Wearable sensor signals | Can future memory survival determine which source errors deserve bits? |
| **C14-2** | Semiconductor computational lithography | Sub-resolution assist features and process-window optimization | Human-annotated image masks | Can individually invisible representation changes jointly improve downstream factual accuracy? |
| **C14-3** | Algebraic statistics and discrepancy theory | Contingency-table moves and circular discrepancy minimization | Executable SQL analytics | Can coordinated quantization errors substantially improve worst-case answers under an exact byte constraint? |

**My strongest recommendation is C14-1.** It has an exact mechanism-specific identity, a clean intervention, and a realistic opportunity to improve both semantic fidelity and encoder efficiency.

All experimental gains below are prospective hypotheses. I verified the central arithmetic and several mathematical identities locally. The real-data GPU experiments remain to be conducted. The novelty claims concern the proposed transfers and their specific mechanisms, with related work identified below. They are not claims of exhaustive publication priority.

---

# Common experimental contract

All three proposals use constrained source coding over a reliable byte stream. This isolates Layer 1 and prevents artificial gains from packetization choices.

| Contract item | Requirement |
|---|---|
| Wire | Exactly \(B\) bytes per declared source unit, including indices, modes, scales, headers and padding |
| Channel | Identical all-delivered trace for every method |
| Shared state | Frozen, training-only dictionaries and decoder parameters, capped at 16 MiB per method |
| Working memory | Same 2 GiB auxiliary working-memory allowance per method, excluding benchmark data and framework overhead |
| Block coding | All observations within the declared latency unit may be jointly coded |
| Adaptive selection | Any source-dependent codec selection must pay its mode bits |
| Evaluation | Paired comparison on independent held-out units, with methods selected using validation data |
| Statistical acceptance | Paired bootstrap confidence intervals over independent units, with Holm correction across the three primary tests |

A lossless channel makes GF(256) parity unnecessary. Any RS-protected representation can be reproduced by sending its information symbols and spending the remaining bytes on additional source information or padding. Thus, the comparison includes systematic RS constructions through their no-parity upper envelope.

All proposed decoders, certificates, search operators and intermediate representations are available to competing methods. Each experiment includes an unrestricted competitor allowed to combine them.

The intervention arms execute both scoring computations and select between their outputs using one fixed experimental switch. This keeps operation counts identical even when one score is cheaper.

---

# C14-1 — Preisach-memory-aware semantic compression

**Source field:** Ferromagnetic hysteresis and materials physics  
**Modality:** Multivariate wearable sensor signals  
**Recommended priority:** First

## 1. Transferred mechanism and three-minute scientific question

A Preisach hysteresis model represents a history-dependent system as a collection of threshold relays. Each relay remembers its previous state until an observation crosses one of its switching thresholds.

The underlying physics includes **return-point memory** and the **wiping-out property**. Subsequent input excursions selectively erase previous state differences. These are established mechanisms in [Preisach hysteresis research](https://www.mdpi.com/1996-1944/16/6/2422).

Transfer this mechanism into a wearable-device encoder that must communicate sensor history before the receiver specifies its event-detection thresholds.

A reconstruction error at time \(t\) may disappear one sample later. A much smaller error can persist for hundreds of samples across a family of event detectors.

The encoder should consequently value a candidate correction according to the downstream memory that it repairs.

> **Three-minute question:** At identical wire rate and encoder compute, does knowing how long a reconstruction error survives in future executable queries outperform waveform distortion, peak preservation and ordinary task-aware quantization?

This extends beyond conventional [time-series threshold-query indexing](https://heltzi.github.io/publications/a17-zacharatou.pdf) by targeting the complete history-dependent output of an unknown receiver query.

## 2. Exact wire, compute and quantitative phenomenon

### Source and receiver contract

Use two contiguous 1,024-sample smartphone accelerometer episodes per participant, one walking and one jogging.

Convert each sample into acceleration magnitude. Define 32 ordered thresholds using training-subject quantiles.

For every threshold pair \(i<j\), execute

\[
s_t^{ij}=
\begin{cases}
1 & x_t\geq \theta_j,\\
0 & x_t\leq \theta_i,\\
s_{t-1}^{ij} & \text{otherwise}.
\end{cases}
\]

Initialize each episode with state zero.

The receiver may ask for any threshold pair and any time interval after transmission.

There are

\[
\binom{32}{2}=496
\]

detectors and exactly

\[
496\times2,048=1,015,808
\]

binary execution outputs per source unit.

The primary metric is normalized execution disagreement across this entire tensor. Secondary metrics are event onset-time error, event-duration error and worst-decile detector disagreement.

### Wire contract

| Budget per participant block | Bits per original sample |
|---:|---:|
| 128 B | 0.5 |
| 256 B | 1.0 |
| 384 B | 1.5 |

A concrete initial encoder partitions the sequence into 256 eight-sample vectors and uses shared 16-, 256- or 4,096-entry codebooks respectively.

These are starting representations. Validation also considers entropy-coded, variable-length and cross-vector alternatives.

### Verified analytical phenomenon

Consider a candidate replacement of a waveform segment ending at \(b\). For relay \(r\), let \(\tau_r\) be the first subsequent reconstructed sample that forces that relay into a definite state.

If two candidates leave different terminal states, their subsequent relay outputs remain different exactly until \(\tau_r\).

Let \(y_{rt}\) be the exact original execution output. The difference in future Hamming loss between terminal states one and zero is

\[
\boxed{
C_r(1)-C_r(0)
=
\sum_{t=b+1}^{\tau_r-1}(1-2y_{rt})
}
\]

with the episode boundary used when no reset occurs.

This gives an exact suffix contribution for each relay without replaying every future sample for every candidate.

A correction can therefore have zero future value or affect hundreds of subsequent decisions despite identical instantaneous reconstruction error.

I checked this identity on 10,000 randomized arithmetic cases with no disagreement against explicit replay. This is an identity check, not experimental evidence of compression gains.

### Proposed encoder

1. Initialize using waveform or execution-aware vector quantization.
2. Compute backward relay reset positions and signed suffix costs.
3. Evaluate candidate vector replacements using exact within-vector execution and cached suffix costs.
4. Perform a forward coordinate sweep.
5. Refresh the backward cache and repeat for a fixed number of sweeps.

Within a forward sweep, the unprocessed suffix remains unchanged, allowing exact reuse of the cached future costs.

**Prospective prediction:** An 8–20% relative reduction in execution disagreement at 256 B compared with the strongest conventional matched-search encoder, concentrated in long-memory detector pairs.

## 3. Competing explanations

**H1 — Memory survival drives semantic distortion.**

The causal quantity is the signed duration for which a candidate state discrepancy survives future resets. Correctly matching this duration to individual relays improves allocation.

**H2 — Ordinary event preservation explains the improvement.**

Peak magnitudes, threshold distances and local transition frequency already contain the useful information. Explicit memory survival contributes little beyond general task-aware search.

## 4. Decisive single-variable intervention

### Permute the association between relays and their future costs

Construct two arms using identical initial codewords, candidate sets, sequence lengths, search iterations, solver operations and transmitted bits.

- **Treatment:** Each relay receives its actual signed suffix cost.
- **Control:** Permute suffix costs among relays matched by threshold width, current state and local transition-frequency bin.

Compute both score tensors in both arms. Only the relay-to-cost correspondence used for candidate selection changes.

The control preserves the marginal distribution of memory costs and most local signal information.

Under H1, destroying the correspondence should selectively harm long-memory relays. Under H2, the effect should be small.

## 5. Deadliest baselines and KILL criteria

| Baseline | Threat addressed |
|---|---|
| Shifted scalar quantization, predictive DPCM, Rice coding | Elementary waveform coding |
| Direct entropy coding of the 33 threshold-rank symbols | Cheap executable sufficient statistic |
| Run-length coding of threshold states and extrema | Direct transmission of event information |
| Piecewise-linear simplification and wavelet coding | Classical temporal compression |
| PCA-VQ, residual VQ and learned 1D autoencoder | Strong learned representation |
| Beam search over detector states | Direct task optimization |
| Generic segment-tree or cached executable replay | Equivalent computation without the physics interpretation |
| Unrestricted joint block coding | Artificial vector partition advantage |

The direct rank sequence is especially dangerous. Its ideal uniform fixed-block representation requires approximately

\[
2,048\log_2(33)\approx10,331\text{ bits},
\]

but its empirical entropy may be far smaller. It must actually be compressed and compared.

**KILL immediately if any of the following holds:**

- Direct rank or event coding matches or beats the proposed frontier.
- The 256 B execution-error reduction is below 8%, or its corrected confidence interval includes zero.
- Permuting the future-cost correspondence worsens execution error by less than 3% relative.
- The apparent improvement vanishes against equally budgeted generic exact-search implementations.

If generic replay produces identical solutions, retain a computational contribution only if the proposed implementation demonstrably reduces encoder time by at least \(2\times\) at matched output quality.

## 6. Dataset and feasibility

**Public dataset:** [UCI WISDM Smartphone and Smartwatch Activity and Biometrics](https://archive.ics.uci.edu/dataset/507/wisdm%2Bsmartphone%2B).

The dataset contains 51 participants performing 18 activities, with raw smartphone and watch accelerometer and gyroscope measurements recorded at 20 Hz. [UCI dataset description](https://archive.ics.uci.edu/ml/machine-learning-databases/00507/WISDM-dataset-description.pdf).

**Independent statistical unit:** One participant. All episodes and devices belonging to that participant remain in the same split.

Use a deterministic participant-level split of 15 training, six validation and 30 test participants, subject to the required recording availability.

| Stage | Estimated budget |
|---|---:|
| Parsing, threshold construction and reference execution | 3 CPU-min |
| Codebook and small autoencoder fitting | 5 GPU-min |
| Classical, learned and direct-event baselines | 9 GPU-min |
| Matched search and intervention | 13 GPU-min |
| Verification and statistical tests | 3 CPU-min |
| **Total** | **27 GPU-min + 6 CPU-min** |

The relay states and suffix operations are dense Boolean and integer tensor operations suitable for batched PyTorch execution on the A800.

**Main risk:** Direct entropy-coded threshold ranks or generic dynamic optimization may absorb the entire gain. This makes C14-1 unusually falsifiable.

---

# C14-2 — Nonprinting assist features for semantic mask transmission

**Source field:** Computational lithography and semiconductor manufacturing  
**Modality:** Human-annotated image geometry  
**Recommended priority:** Second

## 1. Transferred mechanism and three-minute scientific question

In semiconductor lithography, a mask designer can place **sub-resolution assist features** that do not themselves print as intended structures. Their interaction with the imaging process improves the fidelity of neighboring structures over different operating conditions.

This mechanism underlies optical proximity correction and robust inverse lithography. See the [review of inverse lithography technology](https://www.nature.com/articles/s41377-025-01923-w) and the [ICCAD discussion of nonprinting assist features](https://cecs.uci.edu/~papers/compendium94-03/papers/2002/iccad02/pdffiles/06b_1.pdf).

Transfer the principle to an instance-mask codec whose receiver performs rasterization, area averaging and thresholding at unknown spatial resolutions and grid alignments.

A pair of small reconstruction changes can improve many downstream rasterizations even when neither change independently alters the nominal displayed mask.

> **Three-minute question:** Does explicitly searching for jointly useful, nominally invisible mask corrections improve factual geometry across unseen rasterization conditions at the same wire budget?

Existing compact shape representations include [DCT-Mask](https://arxiv.org/abs/2011.09876) and [PCA, sparse and autoencoder-based mask representations](https://www.sciencedirect.com/science/article/abs/pii/S0031320321006816). The proposed contribution is the search for nonlinear assist-feature interactions under a finite representation budget.

## 2. Exact wire, compute and quantitative phenomenon

### Source and receiver contract

Use a human-annotated instance mask normalized into a canonical \(64\times64\) object-local coordinate system.

Both sides know the coordinate convention. Neither receives the original mask, object label, image identifier or bounding-box geometry as hidden side information.

For every valid spatial placement of a square window with width

\[
w\in\{2,4,8\},
\]

the receiver computes whether the foreground occupancy reaches each threshold

\[
q\in\{0.25,0.5,0.75\}.
\]

This produces exactly

\[
3(63^2+61^2+57^2)
=\boxed{32,817}
\]

binary geometric answers.

Reserve widths 3 and 5 as unseen rasterization conditions.

Primary distortion is the equally weighted mean disagreement over window widths and thresholds. Also report native-mask IoU, boundary F-score and held-out-window disagreement.

### Wire contract

| Budget | Bits per original mask pixel |
|---:|---:|
| 48 B | 0.09375 |
| 64 B | 0.125 |
| 96 B | 0.1875 |

A concrete 64 B candidate representation consists of a 32 B shared-codebook reconstruction followed by sixteen 16-bit localized edit instructions.

Each edit instruction contains:

- 12-bit anchor coordinate on the \(64\times64\) grid.
- 4-bit local offset or edit-pattern index.

Invalid patterns have a deterministic no-op interpretation.

The base allocation is optimized on validation data. Alternative allocations, direct coding, and unrestricted learned codecs are all allowed to use the entire budget. Source-dependent choices pay their signaling cost.

### Verified analytical phenomenon

Let \(j\) be the foreground count in a window, \(k=\lceil qw^2\rceil\), and

\[
f(j)=\mathbf 1[j\geq k].
\]

For two candidate pixel edits with count contributions \(a,b\), define the interaction

\[
I_{ab}
=f(j+a+b)-f(j+a)-f(j+b)+f(j).
\]

Consider \(j=k-2\) and \(a=b=1\). Then

\[
f(j)=f(j+a)=f(j+b)=0,
\qquad f(j+a+b)=1.
\]

Therefore,

\[
\boxed{I_{ab}=1}.
\]

Neither individual correction changes the answer, but their combination does.

For one-pixel flips, the interaction can only occur within a narrow band around the threshold. This gives an exact way to screen candidate pairs before expensive evaluation.

I checked the interaction-support property across 40,068 combinations of window sizes, counts, thresholds and one-pixel count changes.

### Proposed encoder

1. Decode a compact base mask using a shared representation.
2. Identify near-threshold windows using integral images.
3. Enumerate spatially local correction pairs.
4. Calculate their signed joint effect across the rasterization family.
5. Prefer corrections that leave nominal aligned \(4\times4\), 50%-threshold outputs unchanged while improving other answers.
6. Apply exact rate-distortion selection and retain the best decoded result.

The nominal-invisibility preference is a tunable search prior. The unrestricted comparison may discard it entirely.

**Prospective prediction:** A 10–20% relative reduction in multi-resolution query disagreement at 64 B, with at least 5% improvement on unseen window widths.

## 3. Competing explanations

**H1 — Nonlinear assist-feature interactions matter.**

The useful corrections have substantial signed second-order effects. Their joint value cannot be reliably inferred by adding their separate benefits.

**H2 — Multi-scale boundary optimization is sufficient.**

The apparent gain comes from spending more bits near boundaries and optimizing several rasterizations. Explicit interaction information adds little once these factors are controlled.

## 4. Decisive single-variable intervention

### Remove only the interaction term

For each candidate pair, calculate the individual improvements \(g_a,g_b\) and exact joint improvement \(g_{ab}\).

Define

\[
S_\lambda(a,b)
=g_a+g_b+\lambda(g_{ab}-g_a-g_b).
\]

- **Treatment:** \(\lambda=1\).
- **Control:** \(\lambda=0\).

Both arms calculate all three improvements, retain the same number of candidates and run the same exact final reranking procedure.

The only difference is whether the interaction term informs the shortlist.

Both arms have identical access to boundary maps, nominal-invisibility checks, reconstruction networks, wire formats and candidate geometries.

H1 predicts a measurable loss when interaction information is removed, particularly near narrow structures and concave boundaries.

## 5. Deadliest baselines and KILL criteria

| Baseline | Threat addressed |
|---|---|
| Bit-packed masks, RLE, contour chain coding and PNG | Direct lossless transmission |
| Adaptive polygon simplification and differential vertex coding | Highly efficient geometric representation |
| Quadtree, Haar and progressive bit-plane coding | Classical multiresolution compression |
| Signed-distance transform with scalar or vector quantization | Continuous boundary reconstruction |
| DCT-Mask, PCA-VQ, learned mask autoencoder | Established compact shape coding |
| Direct compressed occupancy pyramids | Bypassing mask reconstruction |
| Unrestricted pair search and generic analysis-by-synthesis | Generic nonlinear optimization |
| Conditional generative decoder with matched sampling budget | Learned shape priors |

For generative receivers, allow shared conditional transport or posterior-mean rectified-flow refinements within the same compute envelope, following the general approach of [PMRF](https://arxiv.org/abs/2410.00418). All outputs are evaluated against the actual annotated geometry.

Object-category transmission cannot solve the evaluation because each object has tens of thousands of independently specified spatial queries.

**KILL if:**

- Polygon or signed-distance coding dominates at two of the three rates.
- Improvement against the strongest baseline at 64 B is below 10% relative, or statistically inconclusive.
- Removing the interaction term changes disagreement by less than 3% relative.
- Held-out rasterization widths improve by less than 5%.
- Native mask IoU deteriorates by more than one absolute percentage point.

The final condition prevents exploiting a specific rendering family while damaging the underlying geometry.

## 6. Dataset and feasibility

**Public dataset:** [MS COCO 2017 annotations](https://cocodataset.org/#download), with human-provided instance segmentations described in the [original COCO paper](https://arxiv.org/abs/1405.0312).

Only annotation files are needed.

Use 4,096 training images, 256 validation images and 256 held-out evaluation images, with deterministic selection of one eligible non-crowd instance per image. Require a minimum original mask area and nondegenerate bounding box before splitting.

**Independent statistical unit:** Original COCO image ID. Never treat separate windows, pixels, or objects from the same photograph as independent observations.

| Stage | Estimated budget |
|---|---:|
| Annotation parsing and rasterization | 4 CPU-min |
| Compact mask autoencoder and codebooks | 8 GPU-min |
| Classical and learned baselines | 9 GPU-min |
| Sparse pair search and matched intervention | 16 GPU-min |
| Held-out rasterizations and statistics | 4 GPU-min + 2 CPU-min |
| **Total** | **37 GPU-min + 6 CPU-min** |

Precompute pixel-to-window incidence lists. Each pixel belongs to at most

\[
3(2^2+4^2+8^2)=252
\]

scored windows, substantially limiting incremental pair evaluation.

**Main risk:** Adaptive polygon coding may already preserve essentially all useful boundary geometry at these rates. This is the first baseline I would run.

---

# C14-3 — Marginal-preserving discrepancy coding for executable SQL

**Source field:** Algebraic statistics and combinatorial discrepancy theory  
**Modality:** Structured databases and executable query results  
**Recommended priority:** Third, with the strongest mathematical certificate

## 1. Transferred mechanism and three-minute scientific question

In algebraic statistics, contingency tables sharing fixed row and column totals can be connected by elementary \(2\times2\) moves.

A basic move adds mass to two diagonal entries and removes the same mass from the opposite entries:

\[
M=
\begin{bmatrix}
+1&-1\\
-1&+1
\end{bmatrix}.
\]

Every such move preserves both margins. The collection of these moves forms a Markov basis for ordinary two-way contingency tables. See [Dobra's treatment of contingency-table Markov bases](https://sites.stat.washington.edu/~adobra/Files/Papers/dobra-bernoulli.pdf).

Combine this with the discrepancy-theory idea of coordinated rounding, including established [matrix-rounding results](https://arxiv.org/abs/cs/0604068).

The communication problem is to transmit a compact table representation before the receiver chooses arbitrary SQL range aggregations. Independent quantization errors accumulate coherently over some rectangles. Coordinated errors may cancel.

> **Three-minute question:** Can an encoder deliberately arrange quantization errors, while preserving carefully chosen margins, to reduce worst-case executable SQL error beyond classical histograms and learned table compression at identical serialized size?

Classical [wavelet range-query synopses](https://theory.stanford.edu/~matias/papers/mu-range-synopses-05.pdf) already address workload-oriented approximation. The specific proposed transfer is the combination of a byte-bounded integer table, exact marginal discrepancy minimization and algebraic-statistical move search.

## 2. Exact wire, compute and quantitative phenomenon

### Source and receiver contract

For each selected user, take the latest 512 Gowalla check-ins, ordered by timestamp.

Construct a real SQLite table containing weekday and UTC hour. Its corresponding count matrix is

\[
X\in\mathbb N^{7\times24},
\qquad \sum_{ij}X_{ij}=512.
\]

The receiver can request any contiguous weekday interval and any contiguous hour interval.

The complete non-wrapping workload contains

\[
\frac{7\cdot8}{2}\frac{24\cdot25}{2}
=\boxed{8,400}
\]

distinct rectangle queries.

Each answer is verified against exact SQL execution.

The primary loss is maximum absolute count error across all 8,400 queries. Secondary metrics include average absolute error, 99th-percentile error and errors on cyclic time intervals.

### Exact wire representation

Represent the reconstructed count distribution by an integer matrix \(Z\) with \(m\) identical mass units:

\[
Z_{ij}\geq0,\qquad \sum_{ij}Z_{ij}=m,
\qquad \hat X=\frac{512}{m}Z.
\]

There are exactly

\[
N(m)=\binom{m+167}{167}
\]

possible such matrices.

Use enumerative ranking and unranking to serialize the complete matrix as one integer.

I verified the following capacities using exact integer binomial coefficients.

| Wire budget | Maximum \(m\) | Required bits for \(m\) | Required bits for \(m+1\) |
|---:|---:|---:|---:|
| 20 B | 47 | 159 | 161 |
| 28 B | 82 | 224 | 226 |
| 36 B | 128 | 287 | 289 |

The matrix dimensions, total source count and token count are fixed by the experiment. No table-specific codebook, index list or marginal information is sent separately.

For comparison, enumerative coding of every possible original 512-count table would require up to 542 bits. This is a worst-case combinatorial capacity calculation. Actual sparse tables may compress much better.

### Verified analytical phenomenon A — Exact marginal discrepancy bound

For a one-dimensional marginal with cumulative token-scaled mass

\[
u_i=\frac{m}{512}\sum_{j\leq i}x_j,
\]

let \(z_i\) denote the reconstructed integer cumulative mass.

The interval-query error in token units satisfies

\[
\max_{a<b}|(z_b-z_a)-(u_b-u_a)|
=
\max_i(z_i-u_i)-\min_i(z_i-u_i).
\]

The fractional residues of the cumulative errors are fixed by the source.

Let \(G\) be the largest circular gap among the fractional parts of \(u_i\), including the zero endpoint.

Then the minimum achievable worst interval error is exactly

\[
\boxed{
D_{\mathrm{marginal}}^*
=
\frac{512}{m}(1-G)
}
\]

in original-count units.

A common shifted cumulative rounding phase attaining the shortest covering arc achieves this bound. Nonnegative rounded marginal counts follow from monotonicity of cumulative rounding.

I exhaustively checked this formula against integer enumeration for 660 small arithmetic instances.

Apply it independently to weekday and hour margins. The resulting nonnegative integer margins have the same total \(m\), so at least one feasible joint table exists.

This provides an exact lower bound for the worst rectangle error **within the declared token representation**. It is not a universal lower bound over arbitrary codecs.

### Verified analytical phenomenon B — Exact cycle optimization

Choose two rows and two columns and apply a feasible integer multiple \(tM\) of the algebraic move.

For any rectangle query, the count change is

\[
\Delta_R\in\{-t,0,+t\}
\]

in token units.

Consequently the worst absolute rectangle error along that move has the form

\[
F(t)=\max\{A+t,B-t,C\},
\]

where \(A,B,C\) are computed from the current signed residuals.

The best feasible integer step can be found by testing the nearby integers around the intersection and applying the nonnegativity bounds.

This permits exact line minimization without brute-force testing every possible step size.

### Proposed encoder

1. Find optimal rounding phases for the two cumulative margins.
2. Construct a feasible joint integer table using a minimum-cost transportation initialization.
3. Compute the exact worst rectangle witnesses.
4. Generate feasible \(2\times2\) moves that can reduce those witnesses.
5. Apply exact line minimization and repeat under a fixed search budget.
6. Enumeratively encode the resulting table.

**Prospective prediction:** A 12–25% relative reduction in maximum absolute rectangle error at 28 B against the strongest conventional quantization or synopsis baseline.

## 3. Competing explanations

**H1 — Coordinated discrepancy cancellation matters.**

Jointly preserving well-rounded margins prevents repeated errors from accumulating over large families of queries. Structured compensating changes are particularly valuable.

**H2 — Generic constrained optimization explains the result.**

Any strong search over integer table representations, including unconstrained mass transfers and direct minimax optimization, achieves comparable or better accuracy.

## 4. Decisive single-variable intervention

### Destroy alignment of the compensating transfer

Each proposal contains two elementary within-row mass transfers.

- **Treatment:** The second transfer exactly compensates the first transfer's column changes, giving a \(2\times2\) margin-preserving cycle.
- **Control:** The second transfer uses alternative columns, matched for initial mass, transfer magnitude and spatial separation, without enforcing column compensation.

Both arms start from the identical optimally rounded table.

Evaluate equally sized candidate pools with identical feasibility checks, exact rectangle scoring, line-search operations, iteration counts and wire representation.

Only the coupling between the two transfers changes.

Separately include a fully unrestricted competitor that chooses freely between all transfer types.

If H1 is correct, aligned transfers should improve worst-case discrepancy more reliably while maintaining near-optimal marginal accuracy. If the unrestricted competitor consistently wins by violating the margins, the proposed hard constraint is scientifically weakened.

## 5. Deadliest baselines and KILL criteria

| Baseline | Threat addressed |
|---|---|
| Lossless sparse counts, enumerative coding, dictionary coding and general compression | Original table may fit directly |
| Independently shifted scalar quantization | Elementary quantizer advantage |
| Cumulative-sum quantization with optimized common shifts | Classical discrepancy cancellation |
| Largest-remainder rounding and dependent rounding | Known count-preserving methods |
| Haar wavelet and adaptive histogram synopses | Classical range-query optimization |
| Separate marginal coding with low-rank residuals | Simple factorized count model |
| PCA-VQ, learned count autoencoder and shared prototype dictionary | Modern block coding |
| Unrestricted integer transfers and mixed-integer minimax solver | Restricted-search artifact |
| Direct compression of the query-answer surface | Avoiding reconstruction of the original table |

For small validation subsets, run a time-capped mixed-integer optimization over the same token representation. Its feasible solutions enter the baseline frontier, and its solver bounds quantify remaining optimization headroom.

**KILL if:**

- A classical synopsis or compressed exact table dominates the proposed representation at two rates.
- Maximum absolute count error improves by less than 12% at 28 B, or the improvement is statistically inconclusive.
- The aligned intervention contributes less than 4% relative improvement.
- An unrestricted mass-transfer method matches the result at equal compute, with no meaningful convergence advantage for the structured moves.
- Gains disappear on cyclic time intervals or come with more than 10% worsening in mean absolute query error.

## 6. Dataset and feasibility

**Public dataset:** [Stanford SNAP Gowalla check-ins](https://snap.stanford.edu/data/loc-Gowalla.html).

The public collection contains 6,442,890 timestamped check-ins and 196,591 network nodes. Each check-in includes a user ID, timestamp, coordinates and location identifier.

**Independent statistical unit:** One user account with at least 512 valid check-ins. All check-ins from that user belong to a single split.

Use a deterministic user-level split targeting 512 training accounts, 64 validation accounts and 128 test accounts, after verifying eligibility counts. Report the restriction to relatively active users explicitly.

Because social behavior can induce cross-user dependence, also report a sensitivity analysis using friendship-community clusters.

| Stage | Estimated budget |
|---|---:|
| Streaming check-in extraction and SQLite construction | 4 CPU-min |
| Exact references and classical compression | 4 CPU-min |
| Enumerative coding and transportation initialization | 2 CPU-min |
| Vectorized candidate search and intervention | 7 GPU-min |
| Learned baselines | 4 GPU-min |
| Time-capped solver comparisons and statistics | 6 CPU-min |
| **Total** | **11 GPU-min + 16 CPU-min** |

The complete rectangle workload is small enough to evaluate through batched integral-table operations. SQLite serves as the independent execution reference.

**Main risk:** The token lattice itself may be inefficient compared with sparse, learned or marginal-plus-residual coding. The exact discrepancy certificate remains useful even if the proposed representation loses.

---

# Final hostile-audit assessment

| Audit dimension | C14-1 Hysteresis | C14-2 Lithography | C14-3 Algebraic statistics |
|---|---|---|---|
| Distinct external mechanism | Strong | Strong | Strong |
| Real executable semantics | 496 history-dependent detectors | 32,817 spatial queries | 8,400 SQL queries |
| Exact objective reference | Full execution trace | Human-annotated geometry | Exact SQL counts |
| Cheap semantic shortcut explicitly tested | Threshold-rank and event coding | Polygon and occupancy coding | Sparse table and direct-answer coding |
| Exact analytical result | Signed suffix-loss identity | Nonlinear pair interaction and support | Optimal marginal rounding and exact cycle line search |
| Most dangerous alternative explanation | Generic cached replay | Ordinary multiscale optimization | Unrestricted minimax optimization |
| Estimated GPU-minutes | 27 | 37 | 11 |
| Estimated CPU-minutes | 6 | 6 | 16 |
| Overall research priority | **1** | **2** | **3** |

All resource estimates are per proposal, including the planned comparisons, and require a short throughput calibration on the specified A800 environment before confirmation.

## Panel C recommendation

Advance **C14-1** to the first experimental round. Its central scientific claim can be isolated by a single permutation intervention, and the exact suffix identity gives a concrete implementation advantage.

Advance **C14-2** if an initial polygon-coding audit leaves substantial geometric error at 48–96 B.

Retain **C14-3** as the mathematically strongest fallback. Its first experiment should be the classical sparse-table and optimized cumulative-quantization comparison. A decisive loss there would save most of the proposed research effort.