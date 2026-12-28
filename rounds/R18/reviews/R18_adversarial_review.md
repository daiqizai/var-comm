# R18-REV · Independent hostile blind review

## 1. Executive verdict

**Advance Blind-1 only, conditionally, for a maximum of 15 CPU-minutes. Allocate zero A800 minutes this round.**

Blind-4 contains a legitimate causal question but lacks an engineering advantage over decoder restart. Blind-7 contains an interesting algebraic phenomenon but faces a substantially stronger binary-sketch competitor than the dossier considers. The remaining four proposals either rediscover established mechanisms, have inadequate causal identification, or reduce to analytically predetermined outcomes.

This review uses exclusively the supplied dossier and in-memory calculations. Literature novelty scores are necessarily provisional. The dossier's bibliographic claims have not been independently authenticated. No datasets, models, repository history, or holdouts were accessed.

**Locked confirmation holdouts remain at 0/17.**

## 2. Ranking and scores

Each axis is scored independently. High feasibility cannot compensate for a mechanism that is already explained by a classical algorithm.

| Rank | Candidate | Novelty /10 | Mechanistic cleanliness /10 | Hostile-baseline survival /10 | Feasibility & PhD value /10 | Total /40 | Verdict |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | Blind-1 · Topological bottlenecks | 6 | 7 | 5 | 8 | **26** | **ADVANCE** |
| 2 | Blind-4 · Stale acoustic KV memory | 5 | 8 | 3 | 7 | **23** | **DEFER** |
| 3 | Blind-7 · Ternary table synchronization | 6 | 6 | 3 | 6 | **21** | **DEFER** |
| 4 | Blind-2 · Morton dependent rounding | 3 | 8 | 2 | 6 | **19** | **KILL** |
| 5 | Blind-6 · Seven-color speech coding | 2 | 7 | 2 | 5 | **16** | **KILL** |
| 6 | Blind-3 · Diffusion commitment | 4 | 2 | 2 | 5 | **13** | **KILL** |
| 7 | Blind-5 · Bursty supervision | 1 | 6 | 1 | 4 | **12** | **KILL** |

The most promising doctoral question is whether a small number of spatially localized transmission decisions can preserve a large family of **unseen, nonlocal queries**, and whether this advantage survives direct compression of the query-sufficient representation.

That question has an experimentally meaningful failure mode. Several other proposals already have their principal conclusions encoded into their construction.

---

# 3. Individual hostile audits

## Blind-1 — Topological Bottleneck Coding

**Verdict — ADVANCE · 26/40**

### Scientific question

Can communication resources be allocated according to the number of distant decisions an elevation error influences, even when that error is locally negligible?

This is understandable in three minutes, admits an exact reference evaluator, and requires no learned model. Its potential contribution extends beyond terrain if the effect depends on shared decision bottlenecks.

### Simplest alternative explanation

The proposed score is ordinary task-aware distortion minimization. It is evaluated using a query distribution closely related to the one used for optimization. The selected blocks may simply correct locations with unusually consequential reconstruction errors, without establishing any transferable topological mechanism.

### Arithmetic and mathematical audit

The source accounting is correct.

| Component | Bytes |
|---|---:|
| 64² base, 10 bits/sample | 5,120 |
| 45 residual blocks | 2,880 |
| Block indices | 90 |
| Header | 64 |
| Padding | 38 |
| **Source total** | **8,192** |

The RS arithmetic requires clarification. Eight 1,024-byte source packets expand to 10,240 bytes under RS(10,8). The stated 10,320-byte wire budget is consistent with an additional eight-byte header on each of ten packets. Those headers must be explicitly serialized.

The budget is exactly **1.000 source bpp** and approximately **1.260 wire bpp**.

Three substantial problems follow.

**1. The evaluation population changes with the intervention.**

Correcting 45 of 1,024 blocks excludes 4.395% of pixels. For uniformly sampled distinct endpoint pairs, the expected fraction excluded is

\[
1-\frac{62656\cdot62655}{65536\cdot65535}
=8.5960\%.
\]

For two disjoint correction selections, the exclusion union can remove approximately 16.81% of pairs.

This is comparable to or larger than the proposed 10% improvement threshold. More seriously, selection is correlated with terrain difficulty, so the bias need not be small.

All arms must face identical endpoints.

**2. The \(ab\) argument is locally valid but globally insufficient.**

In a merge tree, a binary merge joining components of sizes \(a,b\) governs \(ab\) unordered cross-component pairs. A critical-height perturbation of \(\delta\) contributes \(ab|\delta|\) aggregate absolute error when the tree structure, assignments and merge ordering remain unchanged.

Actual raster corrections can change all three. Multiple blocks can repair the same saddle, expose alternative paths or reverse merge order.

Consequently,

\[
S(B)\ne \sum_{b\in B}S_b
\]

in general. Ranking 45 independent counterfactual improvements can waste most of the budget on redundant corrections.

**3. Sixty-four sender probes may be statistically inadequate.**

If a consequential saddle affects 1% of admissible queries, the probability that all 64 probes miss it is

\[
0.99^{64}=52.56\%.
\]

For a 0.1% saddle, the miss probability is 93.80%.

Selecting the best 45 out of roughly 1,000 noisy estimates introduces substantial winner's curse. A promising mechanism can fail through poor probe coverage alone.

### Deadliest baseline

**Transmit a coarse connectivity representation directly.**

The minimax distance is recoverable from maximum edge weights along minimum-spanning-tree paths, with appropriate endpoint handling. This immediately suggests a task-native codec.

One concrete competitor uses a connected 64×64 grid, a rooted spanning tree with two-bit parent directions, and 12-bit quantized merge-edge weights.

\[
4096(2+12)/8=7168\ \text{bytes}.
\]

That leaves 1,024 bytes for endpoint corrections, root information, quantizer metadata and framing. Edge weights can be derived from exact fine-grid bottleneck distances between neighboring representative terminals.

This is a feasible approximate competitor, not an assertion that coarse terminal assignment is exact. Its weaknesses must be measured on precisely the same fine-grid queries.

The other mandatory competitors are:

- Predictive elevation coding with entropy-coded spatial differences.
- Lossless PNG, JPEG-LS, WebP-lossless and delta compression where available.
- Near-lossless predictive coding with bounded residual error.
- Multiscale Haar and 2D DCT coefficient allocation.
- AVIF with a documented elevation mapping and identical channel protection.
- Residual-energy, curvature, persistence and merge-pair-multiplicity block selection.
- A strong query-aware greedy selector that accounts for interactions among corrected blocks.

A direct 299-bit answer packet cannot cover arbitrary unknown future endpoint pairs. There are

\[
\binom{65536}{2}=2,147,450,880
\]

possible unordered distinct pairs. However, a fixed public query list or tiny set of repeatedly queried terminals would fundamentally weaken the premise. Unseen receiver queries are essential.

### Novelty assessment

Merge trees, minimum spanning trees, contour-tree simplification, topology-preserving compression and task-aware rate allocation are all obvious prior-art neighborhoods. A paper about selecting blocks using merge-height error is insufficient.

The research contribution would require demonstrating a reproducible separation between local reconstruction difficulty and nonlocal decision influence, including transfer to new terrain and query distributions.

### Death prediction

The most likely outcome is a substantial win over residual energy on selected sender-like probes, followed by a much smaller gain on common unseen endpoints. A compact direct connectivity codec or near-lossless predictive codec then erases the communication advantage.

**The cheap pilot is justified precisely because these threats are decisive and testable.**

---

## Blind-4 — Stale Evidence Memory in Whisper KV Cache

**Verdict — DEFER · 23/40**

### Scientific question

After repairing an observation, can historical internal states continue to mediate errors even when the emitted text and current observation are held fixed?

This is the cleanest causal question in the dossier.

### Simplest alternative explanation

A decoder cache is a deterministic function of previous computation. Replacing the observation while retaining states computed from a different observation creates an inconsistent computational state. Recomputing those states restores ordinary model consistency.

That explanation predicts the proposed effect without requiring a new theory of semantic commitment.

### Arithmetic and implementation audit

The stated packet arithmetic is correct:

\[
401\cdot30\cdot8=96,240\text{ bits}.
\]

However, a nominal eight-second, 12-kb/s stream contains 96,000 bits. At 20 ms per packet there are 400 intervals. The extra packet requires explicit accounting for delay, padding or framing.

Likewise, exactly two-fifths of 401 packets is 160.4 packets. The withholding policy must specify a deterministic count or randomization.

The proposed decoder workload is

\[
127680/192=665
\]

token positions per utterance across all arms. This is plausible as a workload estimate, although it does not establish timing feasibility.

The central implementation issue is more serious.

With deterministic evaluation and identical prefix \(p\),

\[
M_B=M_\theta(p,B)
\]

is exactly what a standard repaired-observation prefix prefill computes.

Therefore, the proposed refreshed arm must agree with ordinary forced-prefix recomputation up to numerical precision. Any substantial difference is evidence of an implementation defect.

Additional necessary checks include:

- Define whether the cache contains all six tokens or the first five followed by a common sixth-token readout. The next-token logit must be computed from comparable states.
- Clear all stale cross-attention projections in repaired arms.
- Hold position indices, decoder prompts, acoustic masks and decoding parameters fixed.
- Verify that first-layer historical self-attention K/V are invariant when token embeddings and positions are identical, assuming the standard self-attention-before-cross-attention block ordering.
- Score suffix WER and full WER separately.
- Establish prefix correctness through reference alignment before inspecting continuation outcomes.

The proposed cross-utterance permutation control is incomplete. Norm matching does not preserve temporal structure, layerwise covariance or linguistic alignment.

### Deadliest baseline

**Full decoder restart using repaired audio, with ordinary forced-prefix prefill as the exact mechanistic reference.**

The six-token prefix makes the engineering case particularly weak. A parallel prefix prefill is already the proposed intervention in operational form.

A realistic comparison must include:

1. Unrestricted greedy restart.
2. Unrestricted beam restart.
3. Forced-prefix recomputation.
4. Incremental decoding with stale memory.
5. Selective repair, only if it genuinely avoids substantial recomputation.
6. Lower-rate Opus plus earlier redundant protection.
7. Sender-side ASR and compressed transcription.

A 299-bit transcript accommodates 49 six-bit symbols before overhead. It will not cover every eight-second utterance, but it is a serious competitor for short, predictable speech when the sole objective is transcript recovery.

### Scientific salvage

A stronger project would ask how stale information propagates across layers and time, whether it survives correct long prefixes, and whether selective state repair can recover most of the full-recomputation benefit at materially lower cost.

That requires a genuine long-context or constrained-latency regime. Six tokens do not establish one.

### Death prediction

The factorial experiment produces a measurable cache-mediated WER effect concentrated among incorrect prefixes. Fresh unrestricted decoding dominates the refreshed continuation, and selective repair offers no latency advantage over ordinary prefill.

**Defer until a meaningful repair-versus-restart trade-off exists.**

---

## Blind-7 — The Ternary Archive

**Verdict — DEFER · 21/40**

### Scientific question

When can modular projections of a distributed aggregate recover the exact integer object because the hidden updates possess binary incidence structure?

This is mathematically interesting. The proposed ternary advantage is substantially less secure than it appears.

### Simplest alternative explanation

The method is low-rank finite-field sketching followed by structured list decoding. Its apparent advantage may arise from comparing a small-field sketch against unnecessarily expensive large-field representations.

### Exact rate audit

For 64 coordinates,

| Field | Information bits | Packed bytes |
|---|---:|---:|
| \(\mathbb F_2\) | 64.000 | 8 |
| \(\mathbb F_3\) | 101.438 | 13 |
| \(\mathbb F_{13}\) | 236.828 | 30 |
| \(\mathbb F_{17}\) | 261.598 | 33 |

The 13-byte ternary projection is valid under dense radix packing.

The total wire calculation is also correct:

\[
8(13+2)=120\text{ bytes}.
\]

However, a ternary projection has no intrinsic guarantee of preserving signed integer updates. Recovery requires rank, accessible binary factors, sign identifiability and absence of alternative integer lifts.

### Exact erasure and rank calculation

Assume \(X\) has full column rank \(r\) over the chosen field, the signed update matrix has rank \(r\), projections are independently uniform, and packets are independently erased with probability \(e\).

The probability of spanning the entire update column space is

\[
P_q(r,m,e)=
\sum_{k=r}^{m}
\binom{m}{k}(1-e)^ke^{m-k}
\prod_{i=0}^{r-1}(1-q^{i-k}).
\]

In-memory evaluation gives:

| Rank | Ternary, 8 packets, 0% loss | Ternary, 8 packets, 20% loss |
|---:|---:|---:|
| 1 | 99.985% | 99.775% |
| 2 | 99.939% | 99.115% |
| 3 | 99.802% | 97.244% |
| 4 | 99.391% | 92.334% |
| 5 | 98.164% | 81.117% |
| 6 | **94.528%** | **60.514%** |

These are full-span probabilities, not general information-theoretic impossibility bounds. A decoder exploiting additional structure could sometimes succeed below full span. The proposed full-span enumeration pipeline cannot assume coverage beyond these values.

Even before integer ambiguity, the difficult \(r=6\) regime loses approximately 39.5% of trials at 20% erasure.

### Deadliest baseline — binary projections plus an integer checksum

The strongest overlooked competitor uses exactly the same packet format.

Each 13-byte payload contains:

- Eight bytes for one complete binary projection.
- Four bytes for half of another binary projection, paired across adjacent packets.
- One byte for an independent linear checksum of the integer table modulo 251.

Eight packets consequently provide eight ordinary binary projections and up to four additional complete binary projections.

The checksum resolves information lost by binary reduction, including signs. Projection and checksum vectors are generated from a fixed public protocol.

At 20% erasure, exact enumeration of all 256 packet-survival patterns gives:

| Rank | Ternary full-span probability | Paired binary full-span probability |
|---:|---:|---:|
| 1 | 99.775% | 99.385% |
| 2 | 99.115% | 98.213% |
| 3 | 97.244% | 96.062% |
| 4 | 92.334% | **92.340%** |
| 5 | 81.117% | **86.353%** |
| 6 | 60.514% | **77.445%** |

At rank six, this competitor has a **16.93 percentage-point full-span advantage**.

There is also a tractable factorization argument. Conditional on full binary rank, the symmetric binary update is

\[
E_2=XX^\top.
\]

A full-span projection sketch allows reconstruction of \(E_2\) through an invertible selected sketch submatrix. Alternative full-rank factorizations are related by binary orthogonal transformations.

I enumerated the unordered orthogonal bases over \(\mathbb F_2\) for ranks one through six. The counts are

\[
1,\;1,\;1,\;2,\;6,\;32.
\]

Thus at rank six there are at most 32 such unordered binary factor sets, and at most

\[
32\cdot2^6=2048
\]

signed alternatives before filtering.

With six independently received modulo-251 checksums, a union bound for distinct integer candidates gives

\[
\frac{2047}{251^6}
\approx8.19\times10^{-12},
\]

provided the integer differences remain nonzero modulo 251 and checksum randomness is independent.

This does not prove binary dominance on real cohorts. Binary rank deficiency, duplicated profiles and runtime remain empirical issues. It demonstrates a credible equal-wire competitor that the original experimental design omits.

### The ambiguity intervention is genuine but insufficient

The \(Q=J_5-I_5\) construction is correct:

\[
QQ^\top=I+3J\equiv I\pmod3.
\]

For example, take \(X\) to be five coordinate vectors embedded in 64 dimensions. Both \(X\) and \(XQ\) are binary, with distinct integer Gram matrices and identical ternary reductions.

No number of purely ternary projections distinguishes them.

For an equiprobable indistinguishable pair, exact recovery cannot exceed 50% without additional information. However, the proposed ambiguity can be broken by a tiny secondary-field checksum.

It is therefore evidence of a specific decoder limitation, not yet evidence for a superior communication mechanism.

### IBLT and user-ID reconciliation threat

Six signed raw 64-bit profiles require only

\[
6(64+1)=390\text{ bits},
\]

or 49 packed bytes, when the sender knows the edits.

Six identifiers from a universe of approximately 6,040 users require roughly 78 identifier bits before signs and metadata.

These competitors become decisive when a version log or shared profile dictionary exists. They are inapplicable if the sender receives only an aggregate matrix and neither party can reconstruct historical profiles from identifiers.

That distinction must be established operationally. It cannot be imposed merely to protect the proposed method from reconciliation baselines.

### Death prediction

Ternary recovery works for favorable synthetic factors and fails on dependent or overlapping real profiles. A binary projection-plus-checksum codec wins at higher rank, while ordinary update reconciliation wins whenever source logs are available.

**Defer pending a theoretical characterization of when ternary structure actually provides a rate advantage.**

---

## Blind-2 — Morton Dependent Rounding

**Verdict — KILL · 19/40**

### Simplest alternative explanation

This is randomized first-order error feedback with a space-filling traversal. Its strongest predicted result follows from telescoping cumulative quantization error.

### Exact mathematical audit

Write \(z_i=\lfloor z_i\rfloor+p_i\), and define

\[
e_i=q_i-z_i.
\]

Then

\[
e_i=\{P_{i-1}+U\}-\{P_i+U\}.
\]

For a contiguous run of length \(m\),

\[
\left|\sum_i e_i\right|<1.
\]

The claimed run-count bound follows immediately.

The per-token marginal is indeed preserved for unclipped stochastic rounding under uniform offset. This is a valid and clean controlled intervention.

For one contiguous region, let

\[
s=\left\{\sum_{i\in R}p_i\right\}.
\]

The exact pooled quantization MSE is

\[
\mathbb E[\bar e_R^2]
=\frac{\Delta^2s(1-s)}{m^2}
\leq\frac{\Delta^2}{4m^2}.
\]

Independent rounding gives

\[
\mathbb E[\bar e_R^2]
=\frac{\Delta^2}{m^2}
\sum_{i\in R}p_i(1-p_i).
\]

Consequently, a large aligned-square MSE reduction is nearly predetermined whenever fractional parts are sufficiently dispersed.

The dispersed-set negative control can be actively adversarial. With \(p_i=1/2\) everywhere, errors alternate along the traversal. Selecting only even Morton positions produces pooled MSE \(\Delta^2/4\), whereas independent rounding gives \(\Delta^2/(4m)\).

This is a factor-\(m\) degradation.

### Byte audit

The source budget adds correctly to 156,672 bytes.

Under RS(192,153),

\[
156672/153=1024\text{ bytes},
\]

so encoded data occupy 196,608 bytes. The stated 198,144-byte wire budget requires an additional eight bytes per packet.

The per-image budgets are:

- **9,792 source bytes**
- **12,384 wire bytes**
- **0.49362 wire bpp**

The suggested AVIF comparison must therefore use approximately 9.8 KB of compressed image data per image before matched protection. Allowing 12.4 KB of source AVIF data would unfairly favor that competitor.

### Deadliest baseline

**Multiscale Haar/DCT coding with explicit low-frequency rate allocation.**

There are 16 aligned 8×8 token regions per image. Across 16 images and 32 channels, only 8,192 regional DC coefficients exist.

Giving every such DC coefficient eight bits costs 8,192 bytes across the entire batch. Even FP16 costs 16,384 bytes, roughly 10.5% of the proposed source budget.

The codec can preserve the exact quantities used by the headline falsifier while spending its remaining payload on finer structure.

Additional compulsory competitors are:

- Deterministic 2D Sigma-Delta.
- Floyd–Steinberg and serpentine error diffusion.
- Deterministic Morton error feedback.
- Hilbert traversal.
- Predictive coding of neighboring feature vectors.
- AVIF/WebP with matched RS and receiver DINOv2.
- Direct transmission of class predictions when the task and regions are known.

A fixed 20-class answer costs five bits. About 59 such answers fit below 300 bits. The future-query premise must therefore exclude a predetermined short list of labels.

### Dilution trap

Four validation batches provide only four independent PCA-basis realizations. Sixteen offsets are repeated randomizations, not independent evidence of transfer.

Moreover, the expected downstream effect depends on the surviving margin after PCA, clipping, feature normalization and classification. Large reductions in quantization-only MSE can become negligible relative to those existing errors.

Selecting low-margin queries using noisy arm-specific predictions would introduce post-treatment selection bias.

### Death prediction

Aligned-square MSE improves dramatically. Irregular-object semantic accuracy changes little, deterministic 2D error diffusion matches the method, and transform coding wins at equal wire.

The result would be a useful illustration of discrepancy theory with weak evidence for a new communication principle.

---

## Blind-6 — Seven Colors for Two Voices

**Verdict — KILL · 16/40**

### Simplest alternative explanation

The proposed encoder is a linear syndrome for zero-error distributed source coding on a small conditional confusability graph.

The crystallographic analogy does not change the coding operation.

### Exact mathematical audit

The seven-color property is valid under the specified model.

For a previous cross-band distortion difference \(d\in\{-1,0,1\}\), admissible increments satisfy

\[
u,v\in\{-1,0,1\},\qquad |d+u-v|\leq1.
\]

Exhaustive enumeration gives:

| Previous difference | Admissible increment pairs | Distinct modulo-7 syndromes |
|---:|---:|---:|
| −1 | 6 | 6 |
| 0 | 7 | 7 |
| +1 | 6 | 6 |

The collision vector \((2,-1)\), or its negative, changes the cross-band difference by three and cannot link two admissible candidates.

The strip rate is also correct:

\[
6+\log_2 3+17\log_2 7
=55.309996\text{ bits}.
\]

There are precisely

\[
64\cdot3\cdot7^{17}
=44,665,058,685,543,744
\]

mixed-radix messages, which fit in 56 bits.

The proposed separable comparison is

\[
36\log_2 3=57.058650\text{ bits}.
\]

This is an idealized difference of only **1.748654 bits per strip**. The lower bound needs a precise definition of fixed separable scalar encoding. It does not automatically cover temporal vector encoders, adaptive syndromes or context-conditioned entropy codes.

The seven-byte implementation has just

\[
56-55.309996=0.690004
\]

bits of headroom.

### Real-distortion fragility

Each strip imposes 34 temporal and 18 cross-band inequalities.

Under an illustrative independent violation probability of 1% per inequality,

\[
P(\text{all 52 constraints hold})=0.99^{52}=59.30\%.
\]

Achieving 95% valid strips would require individual violation probabilities below approximately 0.0986% under that independence model.

Real violations are correlated, so these are sensitivity calculations rather than empirical estimates. They expose how unforgiving a zero-exception model is.

A single eight-bit exception every five strips costs 1.6 bits per strip, already consuming over 91% of the purported ideal rate advantage. Detection, location and correction metadata remain to be paid.

The proposed 15% exception-overhead threshold is especially weak. Fifteen percent of 56 bits is 8.4 bits, nearly five times the nominal advantage.

### Deadliest baseline

**Standard joint Slepian–Wolf syndrome coding with an explicitly constructed conditional graph, paired with context-adaptive scalar coding and exact sequence decoding.**

The proposed modulo-seven rule is itself a particular linear coset code. A fair comparison must optimize syndrome rate over the same empirical distortion distribution, allow variable-length coding across many strips, and include synchronization and failure detection.

For acoustic applications, predictive log-mel coding and a receiver-side acoustic estimator may dominate the entire fixed-syndrome scheme.

If downstream speech recognition is the only endpoint, sender ASR and compressed transcript transmission also deserve consideration.

### Death prediction

Synthetic smooth walks give exact recovery by construction. Real acoustic distortions either violate the constraints frequently or are smooth enough that standard predictive and syndrome coding match the seven-color representation.

The numerical margin disappears after exception handling.

**The lemma is correct. The proposed research advantage is fragile and predominantly classical.**

---

## Blind-3 — Irreversible Factual Commitment in Diffusion

**Verdict — KILL · 13/40**

### Simplest alternative explanation

Time-varying Jacobian sensitivity, coupled with spatial alignment between the conditioning perturbation and text strokes, explains the proposed effect.

The cancellation experiment does not isolate irreversible semantic commitment.

### Exact intervention audit

Write a deterministic update as

\[
x_{t+1}=a_tx_t+b_tf_t(x_t,c).
\]

After injecting \(\delta_k\), the first-order displacement two subsequent steps later is

\[
\Delta x_{k+3}
=
(a_{k+2}I+b_{k+2}J_{k+2})
(a_{k+1}I+b_{k+1}J_{k+1})\delta_k
+O(\|\delta_k\|^2).
\]

Subtracting the explicit linear transport leaves

\[
\begin{aligned}
\Delta x^{\rm residual}_{k+3}
={}&a_{k+2}b_{k+1}J_{k+1}\delta_k\\
&+b_{k+2}a_{k+1}J_{k+2}\delta_k\\
&+b_{k+2}b_{k+1}J_{k+2}J_{k+1}\delta_k\\
&+O(\|\delta_k\|^2).
\end{aligned}
\]

The retained terms are first-order effects of the original perturbation. They need not involve nonlinear commitment.

A decisive counterexample exists with a completely linear denoiser.

Set \(a=b=1\), use

\[
J_{\rm early}=
\begin{pmatrix}1&0\\0&0\end{pmatrix},
\qquad J_{\rm late}=0,
\]

and choose aligned and permuted perturbations \(e_1,e_2\).

The early residual after the proposed subtraction is \(3e_1\) for the aligned perturbation and zero for the permutation. Both late residuals are zero.

Thus the desired early-versus-late, aligned-versus-permuted interaction can occur **without nonlinear dynamics, attractors or semantic irreversibility**.

The immediate-cancellation null does not distinguish these explanations.

Early interventions also receive more subsequent denoising steps. Equal input norm fails to equalize downstream amplification.

### Rate and compute audit

A 64×32 two-bit thumbnail occupies

\[
64\cdot32\cdot2=4096\text{ bits}=512\text{ bytes}.
\]

A 12-character six-bit transcript needs 72 bits, or 1.758% of the thumbnail budget.

A 299-bit answer channel accommodates 49 six-bit characters before overhead.

The proposed 7,168 U-Net evaluations in 900 seconds require approximately 7.96 evaluations per second. This is a plausible target, but the dossier does not fully reconcile all seed, guidance, cancellation and perturbation arms with the 112-evaluation-per-image allowance.

### Deadliest baseline

**Sender OCR with confidence-aware transcript coding**, followed by deterministic receiver-side text rendering or direct text delivery.

For visual reconstruction, include protected JPEG/WebP, bicubic interpolation, deterministic SR and OCR-aware SR at identical source bytes.

The scientific intervention additionally requires a local linear-response baseline using Jacobian-vector products and controls matched for downstream propagated effect, spatial frequency and text orientation.

The proposed spatial permutation is deliberately destructive of those properties.

### Death prediction

The headline interaction appears, survives immediate cancellation and disappears after matching linearized downstream sensitivity. Independent of that outcome, direct transcription dominates factual word accuracy per bit.

The scientific claim fails identification before GPU execution.

---

## Blind-5 — Burst Erasures Reverse Reusable Supervision

**Verdict — KILL · 12/40**

### Simplest alternative explanation

The system implements a two-action Bayesian value-of-information calculation. Image classification supplies a scalar multiplier.

### Exact enumeration

I enumerated all 256 eight-slot erasure traces for each persistence parameter.

The supplied expected initial erasure run is correct:

\[
\mathbb E[L]
=\frac12\frac{1-r^8}{1-r}.
\]

For \(g=0.4\),

| Persistence \(r\) | Expected initial erasures | Value of asking A | Value of asking B | A minus B |
|---:|---:|---:|---:|---:|
| 0.05 | 0.526316 | 0.210526 | 0.800000 | −0.589474 |
| 0.50 | 0.996094 | 0.398438 | 0.800000 | −0.401563 |
| 0.95 | 3.365796 | 1.346318 | 0.800000 | +0.546318 |

The channel-specific reversal is real.

The dossier's quoted reversal magnitudes require clarification. The direct conditional action differences are approximately 0.546 and 0.589 in the two extreme channels.

### The 16-function search adds little

Assume independent, balanced binary preferences, additive utility and the stated common classifier advantage.

Enumerating all 16 deterministic Boolean onboarding functions produces only four normalized benefit pairs:

\[
(0,0),\quad(1,0),\quad(0,1),\quad(1/2,1/2).
\]

The last point lies on the segment between asking A and asking B. Random mixtures cannot improve the optimum linear objective.

Therefore, the best fixed function is analytically predetermined.

### Fatal realistic-regime calculation

Assume equal channel priors and the proposed two historical probes.

Exact enumeration of the probe observations and subsequent Markov process gives:

| Channel pair | Best fixed value | Agreement-cue value | Gain | Full two-probe Bayes gain |
|---|---:|---:|---:|---:|
| 0.95 vs 0.05 | 0.800000 | 1.044764 | **0.244764** | 0.245789 |
| 0.95 vs 0.50 | 0.872378 | 0.959111 | **0.086733** | 0.123953 |

The realistic i.i.d.-versus-bursty variant preserves the preferred-action reversal, but **fails the proposal's own 0.15 gain threshold**, even when both probes are used optimally.

This is the critical distinction between a channel-dependent optimum and the value obtainable from a noisy causal channel cue.

### Deadliest baseline

**Exact Bayesian decision optimization or dynamic programming over the 256 traces.**

Fashion-MNIST cannot establish an additional mechanism while its only contribution is \(g=a-0.5\).

The protocol also reserves 20 bits per episode, while the guaranteed onboarding answer and eight two-bit feedback packets account for 17. Probe observations, request signaling, guaranteed-delivery resources and unused bits must be explicitly reconciled.

A direct two-bit onboarding answer would reveal both preferences. That competitor is excluded by the one-bit guaranteed-link assumption, so the physical origin of this asymmetry is essential.

### Death prediction

The Fashion-MNIST experiment reproduces the enumerated value function. More realistic channels produce insufficient predictive information, and heterogeneous real preferences invalidate the scalar reduction without delivering a new learnable mechanism.

**No dataset experiment is warranted for the stated hypothesis.**

---

# 4. Phase-4 authorization — Blind-1 only

## 4.1 Research hypothesis

At fixed wire rate and compute, selecting local corrections according to their effect on shared connectivity bottlenecks reduces unseen distant-query distortion beyond strong reconstruction codecs and direct connectivity compression.

The principal estimand is the incremental benefit of topological influence after accounting for ordinary reconstruction difficulty.

## 4.2 Stage-1 fail-fast experiment

**Hard ceiling of 900 cumulative CPU-seconds, zero GPU usage, zero training, DEV only.**

The following is a proposed experimental protocol. No empirical DEV experiment has been executed in this review.

### Frozen experimental design

| Property | Specification |
|---|---|
| Independent pilot units | Six geographically disjoint DEV tiles |
| Development strata | Four ordinary terrain tiles and two substantially different terrain tiles |
| Raster | 256×256, native elevation values, documented vertical units |
| Connectivity | Four-neighbor graph, fixed boundary convention |
| Source payload | Exactly 8,192 bytes |
| Wire | Exactly 10,320 bytes including ten eight-byte packet headers |
| Corrections | 45 distinct 8×8 residual blocks |
| Sender information | Original tile and 64 fixed sender probe pairs |
| Receiver evaluation | 256 distinct unseen endpoints, common to every arm |
| Primary metric | Mean absolute minimax-height error in metres |
| Secondary metrics | Elevation RMSE, high-percentile bottleneck error, query failure rate and runtime |

### Prevent the endpoint-selection bias

Before any codec runs, reserve 128 correction blocks using a fixed random partition independent of terrain values.

Select two receiver endpoints per reserved block. Every block-selection method is prohibited from modifying those reserved blocks in the primary experiment.

Draw sender probe endpoints outside the reserved blocks. Receiver query identities remain unavailable to all encoders.

Evaluate all endpoint pairs satisfying a predeclared minimum Chebyshev separation of 64 pixels.

This creates up to 32,640 receiver pairs per tile, but still only **six independent pilot units**.

Add a secondary evaluation without the protected-block restriction, retaining one common set of endpoints for all arms. This tests whether the primary design manufactures the effect.

### Required comparison arms

| Arm | Purpose |
|---|---|
| Base only | Establish available improvement |
| Exact residual-SSE ranking | Strong ordinary reconstruction control |
| Gradient and curvature ranking | Local landscape geometry |
| Persistence / merge-pair multiplicity | Cheaper topological heuristic |
| Proposed counterfactual ranking | Candidate mechanism |
| Residual-and-gradient matched permutation | Remove relevant topological alignment |
| Random block selection | Negative control |
| Predictive and near-lossless coding | Strong conventional compression |
| Haar/DCT coding | Multiscale comparison |
| Direct coarse connectivity tree | Task-native bypass |

Precompute the original reference merge tree independently of the sender scorer. Use a verified union-find sweep or equivalent minimum-spanning-tree construction for reference queries.

The evaluator should also be checked against minimax Dijkstra on a fixed subset of pairs.

### CPU feasibility

With 128 reserved blocks, 896 possible correction blocks remain. Complete counterfactual rescoring requires

\[
6\cdot896\cdot65536
=352,321,536
\]

pixel visits before accounting for graph edges, ordering and allocations.

This is plausible for compiled, preallocated implementations. Repeated interpreted graph construction is unlikely to fit.

Use the following sequential caps.

| Work | Maximum CPU-seconds |
|---|---:|
| Serialization, reference checks and codec preflight | 90 |
| Predictive and direct-codec bypass screening | 150 |
| Counterfactual block scoring | 420 |
| Remaining controls and receiver evaluation | 180 |
| Aggregation and audit | 60 |
| **Total** | **900** |

Early termination returns unused compute. Failure to complete within this budget does not authorize an automatic extension.

## 4.3 Immediate stop conditions — S1 through S6

Any triggered condition stops advancement.

| Stop | Exact condition |
|---|---|
| **S1 — Accounting failure** | Any arm exceeds 8,192 source bytes or 10,320 wire bytes, uses uncharged metadata, receives evaluation queries, or fails independent decoding checks. |
| **S2 — Classical bypass** | A predictive lossless codec fits every pilot tile within budget, or a conventional/direct codec has equal or lower aggregate bottleneck MAE than the candidate. |
| **S3 — Insufficient effect** | Proposed ranking improves the equal-tile-weighted primary MAE by less than 10% over exact residual-SSE ranking, or fewer than four of six tiles improve. |
| **S4 — Mechanism failure** | Residual-and-gradient matched permutation retains at least 50% of the proposed improvement over SSE, or the proposed arm fails to exceed a 5% improvement over the matched-permutation mean. |
| **S5 — Transfer or endpoint failure** | Either aggregate transfer-stratum improvement or common unrestricted-endpoint improvement is nonpositive. |
| **S6 — Compute or stability failure** | The complete pilot exceeds 900 CPU-seconds, independent evaluators disagree beyond numerical tolerance, or the proposed gain changes sign across two predefined sender-probe seeds. |

For S4, define retained gain using identical error denominators:

\[
R_{\rm perm}=
\frac{L_{\rm SSE}-L_{\rm perm}}
     {L_{\rm SSE}-L_{\rm topo}}.
\]

Evaluate at least 32 inexpensive matched permutations of the already computed block descriptors, using the same receiver evaluator.

When \(L_{\rm SSE}\leq L_{\rm topo}\), S3 already terminates the proposal.

A lossless codec fitting only a subset of tiles should remain in the competitor set for those tiles through a valid, serialized adaptive mode. It must not be silently removed.

---

# 5. Conjunctive advancement gates — G1 through G7

Passing Stage 1 authorizes consideration of a larger DEV study. It does not establish the scientific claim.

All seven subsequent gates are mandatory.

| Gate | PASS requirement |
|---|---|
| **G1 — Equal wire** | Every decoder consumes a real serialized bitstream. Exactly 8,192 source bytes and 10,320 wire bytes after padding, framing and matched RS. Charge indices, codebooks, quantizer bounds, tree roots, exceptions and mode-selection metadata. Use identical erasure realizations across arms. |
| **G2 — Equal compute** | Identical hardware, thread count and per-tile sender/receiver time ceilings for every competing method. Include candidate selection, transformation, entropy coding, decoding and query-index construction. Allow competitors to spend the full same budget on optimization. Report measured end-to-end cost. Reject any claimed gain requiring a larger compute allowance. |
| **G3 — Clean evaluator** | Independent original-raster reference implementation. Common unseen query pairs across arms. No post-selection of favorable endpoints, distances or terrain classes. Exact reference agreement with independent minimax path evaluation. Positive improvement must survive unrestricted common-endpoint evaluation. |
| **G4 — Negative and permutation controls** | Candidate exceeds matched-permutation MAE by at least 5% and permutation retains less than 50% of the candidate gain over SSE. A predeclared higher-bottleneck-influence stratum must exhibit a larger treatment benefit than a residual-and-gradient matched lower-influence stratum. |
| **G5 — Strongest competitor** | At least 10% relative mean bottleneck-MAE reduction over SSE and at least 5% over the strongest eligible competing codec, including direct connectivity coding, predictive/near-lossless coding, multiscale transforms, AVIF under fair elevation mapping, topology heuristics and interaction-aware greedy selection. No material deterioration in the predeclared tail-error metric. |
| **G6 — OOD transfer** | Freeze the encoder, thresholds and probe policy before transfer. Demonstrate positive improvements in each of at least two predeclared DEV terrain or query-distribution shifts, with at least 5% pooled improvement over the strongest competitor. No transfer-set retuning. |
| **G7 — Independent-unit uncertainty** | Use at least 24 geographically independent DEV regions for the larger study, with at least 12 additional independent transfer regions if accessible. Resample geographic regions using 10,000 paired cluster-bootstrap replicates. Group neighboring tiles from the same correlated region. Recompute strongest-competitor selection inside each replicate. Require the one-sided 95% lower confidence bound on primary improvement to exceed zero for both ordinary and transfer populations. |

The number of DEV regions and effect thresholds above are reviewer-proposed design decisions. They are not claims about the availability of eligible DEV data.

If the independent-unit requirement cannot be met, the result remains exploratory.

### Primary aggregation rule

Use the ratio of equally weighted regional losses:

\[
I(C)=1-\frac{\sum_j L_{\rm topo,j}}
                   {\sum_j L_{C,j}}.
\]

Do not treat individual endpoints, endpoint pairs, sender probes, erasure patterns or bootstrap seeds as independent geographic observations.

For the strongest competitor, use the best predeclared eligible codec or a legitimate adaptive codec with its mode signaled on the wire. Report an additional per-region oracle envelope as a conservative diagnostic.

**No compensatory scoring. Failure of any gate kills the advancement claim.**

---

# 6. What the results would teach the PhD program

## Positive result worth pursuing

Blind-1 would become genuinely interesting if all of the following hold simultaneously:

- Reconstruction RMSE provides a poor predictor of distant-query distortion.
- A small subset of locations explains disproportionate nonlocal decision error.
- The transmission advantage persists after matching residual energy and local geometry.
- Direct compression of the query-sufficient representation cannot achieve equivalent performance at the same practical budget.
- The effect transfers to unseen terrain and changed query distributions.

The resulting doctoral direction would concern **communication for unknown future decisions with shared structural dependencies**.

Terrain would provide an unusually clean initial testbed because exact answers and counterfactual interventions are available without learned evaluators.

## Negative results that remain scientifically informative

| Observed failure | Scientific implication |
|---|---|
| Lossless or bounded-error predictive coding wins | The chosen source rate is outside the regime where semantic allocation is necessary. |
| Direct connectivity-tree coding wins | The relevant research direction is compression of sufficient representations. |
| Matched permutation retains the gain | Conventional local distortion descriptors explain most of the apparent topological benefit. |
| Exact topology scoring works but 64-probe scoring fails | Estimating influence under unknown queries is the central unsolved problem. |
| Independent top-45 ranking fails while greedy selection works | Interaction and redundancy among corrections govern allocation. |
| Gains disappear under unrestricted endpoints | The original exclusion criterion manufactured part of the effect. |
| Gains disappear on new terrain | The mechanism is geographically contingent and lacks demonstrated transfer. |

These distinctions make the proposed pilot useful even if advancement fails.

---

# 7. Final allocation decision

| Candidate | Decision | Authorized pilot budget |
|---|---|---:|
| Blind-1 | **ADVANCE** | **≤15 CPU-min** |
| Blind-4 | DEFER | 0 |
| Blind-7 | DEFER | 0 |
| Blind-2 | KILL | 0 |
| Blind-6 | KILL | 0 |
| Blind-3 | KILL | 0 |
| Blind-5 | KILL | 0 |

**Total recommended allocation — 15 CPU-minutes maximum, 0 A800 GPU-minutes, 0/17 locked holdouts.**

Blind-1 earns a falsification attempt. Blind-4 earns a redesigned scientific contract. Blind-7 earns further mathematical comparison against binary sketches and reconciliation protocols.

None of the seven currently warrants a large-scale experiment, a confirmation-holdout opening, or a claim of established 2024–2026 literature novelty.