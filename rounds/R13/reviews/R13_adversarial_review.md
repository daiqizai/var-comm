# R13-REV — Blind adversarial review

## Executive verdict

**0 ADVANCE · 4 DEFER · 3 KILL**

Blind-5 is the strongest candidate for a redesigned experiment. Blind-4 has the cleanest proposed mechanism comparison. Neither currently establishes a sufficiently discriminating, executable Phase-4 test of its communication claim.

| Rank | Candidate | Clarity /10 | Novelty /10 | Causal identification /10 | Feasibility /10 | Total /40 | Verdict | Decisive weakness |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | Blind-5 | 9 | 5 | 6 | 7 | **27** | DEFER | Exact permutation identity, but weak operational identification |
| 2 | Blind-4 | 9 | 6 | 7 | 3 | **25** | DEFER | Rank-deficient projection and unavailable experimental pipeline |
| 3 | Blind-1 | 9 | 5 | 5 | 4 | **23** | DEFER | Classical scheduling and universal-backbone explanations remain |
| 4 | Blind-6 | 8 | 6 | 5 | 3 | **22** | DEFER | Channel construction confounds repair availability and history dependence |
| 5 | Blind-3 | 9 | 3 | 1 | 9 | **22** | KILL | Explicit superior classical codes at identical packet budget |
| 6 | Blind-2 | 8 | 5 | 4 | 2 | **19** | KILL | Unidentified attention intervention and overwhelming semantic side channel |
| 7 | Blind-7 | 8 | 4 | 3 | 3 | **18** | KILL | Closed-vocabulary shortcut and unresolved stride aliasing |

### Review scope

I used only the supplied dossier and independently checked the arithmetic, probability calculations and constructed counterexamples through in-memory Python enumeration. No files were written.

The dossier-only restriction prevents independent bibliographic verification. Novelty scores therefore condition on the supplied prior-art descriptions. I give no additional novelty credit for assertions that searches found no competing work.

All empirical effect sizes and measured hardware timings remain unverified observations or predictions. Arithmetic consistency does not validate them experimentally.

---

# Blind-1 — Speculative multimodal backbone

**Verdict — DEFER · 23/40**

## 1. Independent quantitative audit

### Bayes rule

Let \(q=P(Y_n=1\mid \mathcal I_n)\), where \(\mathcal I_n\) contains information available before committing computation.

The conditional risk difference is

\[
\mathcal R_F-\mathcal R_R=(1-q)a-qb.
\]

Consequently,

\[
F\text{ is optimal}\iff q>\frac{a}{a+b}.
\]

Correct, assuming positive regrets and no action-dependent future state or resource cost.

For the illustrative table,

\[
a=b=0.04,\qquad q^*=0.5.
\]

| Delivery probability | Risk of \(R\) | Risk of \(F\) | Optimal |
|---:|---:|---:|---|
| 0.1 | 0.158 | 0.190 | \(R\) |
| 0.5 | 0.150 | 0.150 | Tie |
| 0.9 | 0.142 | 0.110 | \(F\) |

Both non-IID chains have stationary marginal \(0.5\). Their optimal illustrative risk is

\[
\frac12(0.158+0.110)=0.134.
\]

The absolute improvement is \(0.016\), or **10.6667%** relative. All stated numbers check out.

A more revealing expression for the per-input advantage over the best history-blind choice between these experts is

\[
V(x)=\frac12\left[
\min\{\mathcal R_R(.5),\mathcal R_F(.5)\}\cdot2
-\sum_{q\in\{.1,.9\}}\min_j\mathcal R_j(q)
\right].
\]

This advantage is positive only when the crossover lies strictly between the two posterior values, apart from degenerate ties.

The advertised reversal follows directly from reversing the transition matrix. It provides little evidence of a newly discovered neural phenomenon.

### Communication and timing

The bit count is correct if each of the 64 packets carries its own four-byte header.

\[
64(2048+4)8=1{,}050{,}624.
\]

A single frame-level header would instead give 1,048,608 bits.

| Timing calculation | Result |
|---|---:|
| Late backbone at minimum | \(82+25.39=107.39\) ms |
| Late head at P99 | \(82+12.93=94.93\) ms |
| Buffered small model at P99 | \(82+8.72=90.72\) ms |
| Buffered small model and separate P99 head | \(103.65\) ms |
| Two sequential median backbones starting at 4 ms | \(56.54\) ms |
| Relaxed deadline, backbone and head using stated P99 values | \(146.50\) ms |

**Important omission:** two full speculative backbones fit comfortably before arrival at the reported median timings. This violates the proposed single-backbone compute constraint but exposes a distinction between a genuine deadline limitation and an imposed compute limitation.

Adding component percentiles does not establish an end-to-end percentile guarantee.

## 2. Deadliest killer baseline

**A shared, modality-dropout-trained backbone with two lightweight conditional heads and a small post-arrival depth adapter.**

Train it against both experts through distillation. Give it the same active computation, total parameter budget, training data and optimization budget as the complete adaptive receiver.

This directly tests whether irreversible specialization actually exists.

## 3. Discriminating experiment and hidden flaws

- Learn the router using only RGB and causal channel history. Per-example ground-truth regrets cannot be deployment features.
- Measure the **best RGB-conditioned, history-blind router**, not merely the best globally fixed expert.
- Freeze expert weights and exchange persistent and alternating channel traces. Require the router to reverse while preserving image distribution and delivery marginal.
- Benchmark compressed depth and the small buffered model using full preprocessing and output costs.
- Charge missed deadlines, model switching, memory traffic and loading both experts.
- Cluster evaluation by scene and channel trajectory. Pixel-level observations are not independent samples.

The Bellman assertion fails if computation creates queues, switching costs or effects on subsequent available resources.

**Phase-4 assessment:** the analytical result is valid but elementary. Training competitive SUN RGB-D specialists, a carefully distilled universal model and buffered competitors is unsupported by the stated local assets and budget.

**Decision:** retain only if pretrained competitive checkpoints become available and a pilot establishes substantial conditional regret crossover.

---

# Blind-2 — Diffusion digit duplication

**Verdict — KILL · 19/40**

## 1. Independent quantitative audit

The packetization is internally consistent.

\[
\frac{128\cdot64}{8^2}=128\text{ blocks},
\]

\[
6+5(4)=26\text{ bits/block},
\]

\[
128(26)=3{,}328\text{ bits}=416\text{ B}.
\]

There are eight blocks and 208 bits, or 26 bytes, per packet. The rate is 0.40625 bpp, excluding headers.

A burst of one to four packets erases 8–32 blocks, or 6.25–25% of the image under the specified block count.

The packet geometry is unspecified. A row-major sequence, rectangular tiling and digit-aligned packetization give substantially different corruption distributions.

### The placebo statistic is insufficient

The proposed quantity

\[
P(\hat T=D\mid T\ne D)-
P(\hat T=D^\star\mid T\ne D^\star)
\]

can compare different underlying populations. Even perfect marginal frequency matching does not resolve this.

For example, an OCR system that always predicts the most geometrically plausible missing character can exhibit positive excess duplication because adjacent digit identities are correlated with address format, typography or target confusion.

Require a common eligible population with

\[
D\ne T,\qquad D^\star\ne T,\qquad D^\star\ne D,
\]

and a paired contrast

\[
\widehat\Delta=
\frac1N\sum_i
\left[
\mathbf1(\hat T_i=D_i)-
\mathbf1(\hat T_i=D_i^\star)
\right].
\]

Even this measures conditional association until internal interventions establish directionality.

The 6 pp, 40%, 2 pp and 0.5 pp thresholds are predictions. None follows from the packetization.

### Statistical burden

For a paired binary improvement of two percentage points, a conventional approximate 80%-power calculation gives

\[
N\simeq
\frac{(1.96+0.84)^2(p_{\rm discord}-.02^2)}{.02^2}.
\]

This requires approximately 1,952–3,912 independent eligible examples at discordance rates of 10–20%, before clustering and multiple comparisons.

Thirty-two denoising steps across four intervention arms imply approximately 250,000–500,000 U-Net evaluations at those sample sizes.

## 2. Deadliest killer baseline

**OCR-aware source coding with robust text transmission.**

A three-digit string requires only ten bits if its length is known. Even a very conservative text packet with length, confidence and redundancy occupies a small fraction of 3,328 bits.

A classical \((16,12)\) packet erasure code could protect 2,496 source bits against any four packet erasures while retaining substantial image information.

The proposed communication objective is extraordinarily vulnerable to separating numerical content from visual reconstruction.

## 3. Discriminating experiment and hidden flaws

The identity transplantation design is scientifically interesting but presently overclaims its isolation.

For a projection \(P\), one can preserve activation norm through

\[
v'=(I-P)v+
\frac{\|Pv\|}{\|Pw\|}Pw,
\]

when the denominator is nonzero and \(P\) is orthogonal.

This guarantees neither style preservation nor identity-specific causal isolation. A linear digit probe can encode stroke shape, brightness, spatial position and image quality simultaneously.

Additional problems include:

- Holding current attention weights fixed does not hold subsequent denoising attention fixed.
- True target and donor boxes may leak annotations unavailable at deployment.
- Selecting a legible donor using post-reconstruction OCR creates selection bias.
- Removing a subspace can improve performance through generic regularization.
- The same visual artifact can fool both OCR evaluators.

The decisive mechanism test is a **randomized, bidirectional donor identity transplant**, with equal-energy controls and separately measured directed changes in target identity. A useful result must survive independent human or sufficiently independent recognition evaluation.

The dossier supplies no trained SVHN conditional diffusion model or independent OCR pipeline. Building those alongside causal probing and thousands of eligible paired evaluations is implausible within the screen.

**Decision:** kill the combined communication proposal. The transplantation question could survive independently as a generative-model interpretability project.

---

# Blind-3 — Execution-certified SQL

**Verdict — KILL · 22/40**

## 1. Independent quantitative audit

This candidate has correct basic probability calculations and a fatal coding comparison problem.

### Packet recovery probabilities

For \(K\sim\operatorname{Binomial}(3,0.7)\),

| Received packets | Probability |
|---:|---:|
| 0 | 0.027 |
| 1 | 0.189 |
| 2 | 0.441 |
| 3 | 0.343 |

Thus

\[
P(K\ge2)=0.784.
\]

Each particular singleton occurs with probability \(0.7(0.3)^2=0.063\).

Every two packets recover the parameter. Every singleton leaves exactly 256 equally likely source values under the uniform prior.

The optimal exact-syntax guessing probability **for this code** is

\[
0.784+\frac{0.189}{256}
+\frac{0.027}{2^{24}}
=0.7847382828593255.
\]

The claimed 78.474% is correct. It is not an information-theoretic cap over every possible nine-byte communication protocol.

### Interval certification

Write \(x=65536A+256B+C\).

- \(P_1\) leaves a contiguous set of 256 values.
- \(P_2\) leaves 256 values spaced 256 apart. Its tight containing interval has 65,281 integer points.
- \(P_3\) leaves 256 values of the form \(256B+(B\oplus d)\), plus the upper-byte offset.

For \(P_3\), the tight interval has

\[
65536-2d
\]

integer points, where \(d=B\oplus C\).

The claimed 16-bit interval is a valid conservative enclosure for the latter two packets, although neither feasible set is generally that entire interval.

The monotonicity certificate is sound for a fixed, consistent database snapshot.

For this SQL predicate, certification over \([l,u]\) is equivalent to having no relevant record timestamp in \([l,u)\).

Consequently,

\[
P_{\rm cert}\ge .784+.063(q_{16}+2q_8)
\]

is correct. It is generally a lower bound, since tighter enclosures and occasionally complete-erasure certification are possible.

### Repeated-prefix comparison

Independent recomputation gives:

| Workload | Proposed lower bound | Repeated upper 16 bits | Difference |
|---|---:|---:|---:|
| Sparse | 94.1437% | 97.2027% | −3.0590 pp |
| Mixed | 91.0000% | 77.8400% | +13.1600 pp |
| Dense | 80.2900% | 19.4600% | +60.8300 pp |

The exact displayed-comparator crossover is

\[
.784+.126q_8>.910q_{16}.
\]

The arithmetic is correct. The comparator is inadequately optimized.

## 2. Deadliest killer baseline — explicit superior classical codes

### Attack A: change packetization

If the contract permits nine forward bytes without mandating three equal packets, transmit two complete 24-bit cutoff copies, each with a one-byte header.

This costs eight bytes and gives

\[
P_{\rm exact}=1-.3^2=.91.
\]

It ties the mixed prediction and beats the dense prediction by 10.71 pp, without consulting the database.

This attack depends on the erasure probability remaining unchanged with packet length. The next attacks preserve the original packet lengths exactly.

### Attack B: shifted scalar quantization at identical packetization

Construct a mixed database as follows.

- 60% of upper-byte blocks contain no relevant records.
- The remaining 40% contain timestamps at local offsets

\[
254,766,1278,\ldots,65278.
\]

There are 128 occupied fine intervals in every active block. The 60/40 mixture can be realized exactly over multiple equally weighted auctions.

Therefore,

\[
q_8=.60,\qquad q_{16}=.60+.40(.50)=.80.
\]

In this construction, the proposed code achieves exactly 91%. Its two noncontiguous singleton descriptions cannot certify active blocks even using their tight hulls.

Now transmit three identical descriptions consisting of

\[
(A,J),\qquad
J=\min\left(255,\left\lfloor
\frac{256B+C+1}{256}
\right\rfloor\right).
\]

This is a classical shifted scalar quantizer requiring exactly 16 payload bits per packet.

Every resulting interval is execution-equivalent. The timestamp positions lie precisely at safe upper boundaries.

Hence

\[
\boxed{P_{\rm shifted}=.973>.910.}
\]

**A 6.3 pp improvement with identical packet count, headers, erasure law and certification procedure.**

The code contains no per-query database synchronization.

### Attack C: retain exact recovery from any two packets

Even imposing the original any-two recovery property does not rescue the proposed construction.

Define the reversible change of variables

\[
W=(B+\mathbf1[C=255])\bmod256.
\]

Transmit

\[
(A,W),\quad(A,C),\quad(A,W\oplus C).
\]

Any pair recovers \(W,C\), and therefore \(B,C\).

Independent enumeration over all 65,536 low-word values verifies that every pair is injective. On the active database blocks above, singleton certification probabilities are

\[
\left(\frac{255}{256},0,0\right),
\]

compared with the original

\[
\left(\frac12,0,0\right).
\]

Thus the improved code achieves

\[
\begin{aligned}
P_{\rm cert}
&=.784+.063\left[
.6+.4\frac{255}{256}+2(.6)
\right]\\
&=\boxed{.9225015625}.
\end{aligned}
\]

This provides **92.2502%** against 91.0000%, preserving the same nine bytes and any-two exact recovery.

These counterexamples do not establish a universal optimal code. They establish that the two advertised occupancy probabilities cannot identify the claimed coding advantage.

## 3. Hidden flaws

- UEP/MDC with a common execution certificate already contains the proposed scheme as a special case.
- Altering database occupancy changes the difficulty of functional compression for every receiver. It does not identify a uniquely proposed mechanism.
- Two SQL boundary reads must operate under one consistent snapshot.
- The five reverse bytes, their protection and their latency are insufficiently specified.
- Online occupancy optimization needs precise synchronization accounting.
- Adaptive cutoff distributions may correlate strongly with the private database.
- An algorithmic database coding contribution has a weak source-side AI connection under the stated program boundary.

**Decision:** KILL. The certificate is valid and useful, but the proposed scientific differentiation fails against elementary classical code design.

---

# Blind-4 — Iterative Procrustes projection

**Verdict — DEFER · 25/40**

## 1. Independent quantitative audit

### Communication rate

Each packet contains

\[
4+2+6+8=20\text{ B}.
\]

Four packets yield 640 bits per 500 ms, or 1,280 bps.

Raw transmission costs

\[
3(100)(16)=4800\text{ bps}.
\]

The reduction factor is exactly 3.75.

Of the 80 transmitted bytes, 16 are headers, 32 are repeated second-moment metadata, and only 32 carry complementary temporal latents.

### Gilbert–Elliott calculation

Assuming a stationary deterministic-erasure bad state and mean bad-run length two,

\[
P(B\to G)=.5,
\]

and stationarity requires

\[
P(G\to B)=\frac{.2(.5)}{.8}=.125.
\]

Enumeration of all 16 four-packet state sequences produces:

| Received packets | Exact probability | Percentage |
|---:|---:|---:|
| 0 | \(1/40\) | 2.50000% |
| 1 | \(1/16\) | 6.25000% |
| 2 | \(87/640\) | 13.59375% |
| 3 | \(77/320\) | 24.06250% |
| 4 | \(343/640\) | 53.59375% |

All advertised probabilities are correct under this convention.

RS(4,2) fails with fewer than two arrivals, giving 8.75% outage.

However, one received metadata-bearing packet does not imply successful phase recovery. Metadata availability and waveform decodability are different events.

### Projection theorem

Suppose first that \(L\in\mathbb R^{3\times3}\) is invertible. Every feasible waveform can be represented as

\[
Y=LQ,\qquad QQ^\top=I_3.
\]

The constrained objective becomes

\[
\|LQ-Z\|_F^2
=\operatorname{tr}(\tilde G)+\|Z\|_F^2
-2\langle Q,L^\top Z\rangle.
\]

For a thin SVD with all three orthonormal directions,

\[
L^\top Z=U\Sigma V^\top,
\]

the maximizer is \(Q=UV^\top\), yielding

\[
YY^\top=LU V^\top VU^\top L^\top=LL^\top.
\]

The optimum squared distance is

\[
\operatorname{tr}(\tilde G)+\|Z\|_F^2
-2\|L^\top Z\|_*.
\]

This validates the formula with the appropriate SVD convention.

### Fatal qualification about compact SVD

If “compact” means retaining only nonzero singular directions, the asserted formula can be infeasible.

Take

\[
L=I_3,\qquad
Z=
\begin{bmatrix}
1&0&\cdots\\
0&0&\cdots\\
0&0&\cdots
\end{bmatrix}.
\]

The rank-one compact SVD yields

\[
YY^\top=\operatorname{diag}(1,0,0)\ne I_3.
\]

The implementation must complete the orthonormal directions or use a proper rank-\(r\) factorization of the target Gram matrix and complete the required directions there.

This matters particularly in low-energy, nearly rank-deficient and heavily erased blocks.

### Sign and temporal ambiguity

Ordinary paired singular-vector sign changes cancel in \(UV^\top\). Rank-deficient null-space choices remain nonunique.

Much more importantly, for any orthogonal temporal transformation \(H\),

\[
(XH)(XH)^\top=XX^\top.
\]

This includes temporal reversal, circular shifts and global polarity reversal.

The transmitted Gram matrix cannot determine arrival time, temporal direction or absolute waveform polarity.

Also, \(XX^\top\) is an uncentered second moment. Calling it covariance requires an appropriate centering convention.

## 2. Deadliest killer baseline

**A separately trained Gram-conditioned iterative decoder with unconstrained intermediate states and one exact final projection.**

Supply \(L\) directly to every refinement stage, allow it to use its saved computation productively, and train it specifically for the outside-loop schedule.

A shared-weight outside-loop decoder can be inferior simply because its intermediate distribution differs from the training distribution.

## 3. Discriminating experiment and hidden flaws

The inside-versus-outside comparison is the strongest causal design in this dossier, subject to several corrections.

- Arm A executes four projections. Arm B must execute exactly three discarded projections and one final projection.
- Compare actual latency and memory traffic alongside MACs. SVD overhead is hardware-dependent.
- Report normalized numerical residuals against the decoded \(\tilde G\), and separately report quantization error against the true \(G\).
- Define behavior for the 2.5% complete-erasure blocks.
- Exclude artificial block-boundary arrival cues and noncausal picker context.
- Cluster by earthquake and hold out stations. Multiple traces from one earthquake cannot be treated as independent evidence.
- Include a Gram-mismatched control and an oracle-unquantized Gram control.
- Require an independent picker and event-free false-alarm evaluation.

The proposed F1, median timing and noise thresholds remain empirical predictions.

**Phase-4 obstacle:** no local INSTANCE corpus, trained waveform codec or frozen picker is established. The documented environment also lacks part of the seismic processing stack. Forty-five GPU-minutes is insufficient evidence of feasibility for the full evaluation and retraining plan.

**Decision:** DEFER. Correct the rank theorem and establish a ready-to-run seismic pipeline. This candidate has a potentially worthwhile causal mechanism.

---

# Blind-5 — Marginal-preserving VAR coupling

**Verdict — DEFER · 27/40**

## 1. Independent quantitative audit

### Bit accounting

The transmitted token count is

\[
1+4+9+16+25+36+64=155.
\]

With 4,096 codebook entries, each token requires 12 fixed-length bits.

\[
155(12)=\boxed{1{,}860\text{ bits}},
\]

\[
\frac{1860}{256^2}=0.02838134765625\text{ bpp}.
\]

Correct, excluding framing, class conditioning, object selection and other side information.

### Does the permutation actually work for one fixed image prefix?

**Yes. This is mathematically legitimate.**

Fix a single \(Y=y\). Let \((A_i,B_i)\), \(i=1,\ldots,M\), be independently sampled candidate maps.

For every location in region \(B\),

\[
\sum_i\mathbf1[B_{\pi(i),j}=k]
=
\sum_i\mathbf1[B_{i,j}=k].
\]

Every location in \(A\) is unchanged.

The transformation preserves considerably more than token marginals. It preserves the complete empirical distribution of each region separately.

It changes their empirical joint distribution.

A simple conditional example uses two binary candidates,

\[
(0,1),(1,0).
\]

Swapping the second components yields

\[
(0,0),(1,1).
\]

Both marginals remain exactly balanced. Agreement increases from zero to one.

This example requires only one fixed prefix.

### What the intervention cannot achieve

If the generated candidates and assignment depend on the source only through \(Y\), then

\[
X\longrightarrow Y\longrightarrow
\{Z_i,Z'_i\}
\]

forms a Markov chain. In particular,

\[
I(X;Z'_1,\ldots,Z'_M\mid Y)=0.
\]

The decoder cannot create additional information about the actual source beyond the prefix.

It can improve estimation by assigning probability mass more effectively under its learned conditional prior.

For any additive statistic,

\[
f(A,B)=g(A)+h(B),
\]

the empirical average is exactly invariant to permutation. A nonlinear relational statistic can change.

That distinction is the valid core of this proposal.

### Native versus random permutation

Under genuine conditional parallel sampling of disjoint token positions,

\[
P(A,B\mid Y)=P(A\mid Y)P(B\mid Y).
\]

Consequently, a random independent reassignment has the same distribution as native sampling.

The random-permutation arm is a valuable implementation check. A substantial systematic native-versus-random difference would suggest hidden coupling, selection, RNG handling or a conditional factorization failure.

## 2. Deadliest killer baseline

**A direct prefix-conditioned wrist-order classifier trained on exactly the transmitted 155 tokens.**

It receives identical information, avoids 32 generative reconstructions and directly estimates

\[
P(R(X)=1\mid Y).
\]

For the stated semantic endpoint, this is more fundamental than comparing two generative refiners.

A second devastating comparator is to remove one 12-bit coarse token and use one of the released bits to transmit an encoder-estimated wrist-order label. Its accuracy must be measured using an actual source-side estimator, not ground-truth annotations.

## 3. Discriminating experiment and hidden flaws

### The most serious experimental ambiguity

“Average over all 32 reconstructions” could mean three different estimands.

1. Average per-reconstruction classification error.
2. Majority-voted wrist relation.
3. Wrist relation estimated on the pixel-averaged reconstruction.

These are mathematically different. Pixel averaging can create physically meaningless bodies. Majority voting can amplify minute changes in sampling probabilities.

Pre-register the primary estimand before inspecting results.

### Marginal preservation stops at the intervention scale

Re-pairing 10×10 token maps changes later conditional distributions at 13×13 and 16×16 scales.

Therefore, final wrist localization marginals need not be preserved.

A gain could come from improved individual wrist predictions, segmentation, visibility or pose-detector confidence. Matching post-intervention confidence can itself induce selection bias.

The appropriate analysis requires pre-intervention stratification and explicit downstream marginal measurements.

### Additional leakage and fairness risks

- COCO ground-truth person boxes, wrist locations and visibility must not define the deployed region split.
- The selection of which person to evaluate must be fixed independently of decoder output.
- Object-class conditioning must be fixed, inferred from the prefix, or charged.
- The 32 samples are repeated observations of one image. The independent experimental unit is the image.
- Computing a full assignment involves 1,024 candidate-pair scores before assignment overhead.
- All competing systems deserve the same decoder computation budget.
- A learned pose compatibility function may directly optimize anatomical plausibility while producing the wrong source-specific relation.

### Prior-art overlap

On the dossier's own account, Logit Refiner already supplies the mean-field diagnosis and a practical joint-coherence method. SAVAR supplies progressive communication. ATLAS supplies multi-path spatial reasoning.

The remaining contribution is a controlled finite-sample coupling intervention. That is narrower but potentially scientifically useful.

**Why no advancement:** the available VAR and COCO assets make a meaningful mechanism pilot plausible. The complete proposed comparison lacks demonstrated access to independent pose evaluation, the relevant modern refiner and a compute-matched side-channel frontier.

More importantly, the current primary endpoint cannot separate improved generative plausibility from improved source-specific communication.

**Decision:** DEFER. Highest priority for redesign. Require the direct prefix classifier and a source-estimated semantic side channel before reconsideration.

---

# Blind-6 — Reordered speech conditioning

**Verdict — DEFER · 22/40**

## 1. Independent quantitative audit

### Wire rate and timing

At 16 kHz, a 20 ms frame contains 320 samples.

Four-bit ADPCM therefore requires 160 bytes. Including the two four-byte overhead fields gives

\[
168(8)/.020=\boxed{67{,}200\text{ bps}}.
\]

The timing arithmetic is correct.

| Operation | Time |
|---|---:|
| Available speculative window | 17.5 ms |
| Waiting followed by minimum large-generator inference | 24.13 ms |
| Four minimum-time replay steps | 18.52 ms |
| Waiting followed by median small-generator inference | 19.773 ms |
| Waiting followed by stated ADPCM decode | 19.502 ms |

The small buffered generator is feasible at the reported median. Its deadline reliability remains unproven.

### Channel marginals

Assuming mean good-run length 68 and mean burst length 12,

\[
P(\text{on time})=\frac{68}{80}=.85,
\]

\[
P(\text{delayed})=\frac4{80}=.05,
\]

\[
P(\text{permanent loss})=\frac8{80}=.10.
\]

The specified ranges alone do not establish these means. The distribution over run lengths must be fixed.

### Repair opportunities

For Channel A, the initial four missing frames arrive late at missing-frame positions \(4,5,6,7\), indexing from zero.

| Burst length | Direct late arrivals during burst | Frames potentially benefiting from repaired history |
|---:|---:|---:|
| 10 | 4 | 6 |
| 12 | 4 | 8 |
| 14 | 4 | 10 |

Thus

\[
\frac{E[L-4]}{E[L]}=\frac8{12}=\frac23
\]

is correct for **potentially affected concealment decisions**.

It does not represent eight distinct authentic repairs.

Channel B has zero direct delayed arrivals during the missing portion. Its late evidence arrives during subsequent good frames.

This creates a substantial opportunity imbalance.

## 2. Deadliest killer baseline — forward redundancy

The rate budget makes aggressive redundancy entirely plausible.

### Can 168 bytes protect a complete 14-frame burst?

**Yes for eventual recovery under a redesigned codec. No for guaranteed recovery before the specified 20 ms playout deadlines.**

Consider two explicit constructions.

#### Construction A — exact delayed duplication

Use each packet for

- 4 bytes of header,
- 82 bytes of current compressed speech,
- 82 bytes duplicating the compressed frame from 14 frames earlier.

The primary rate is 32.8 kbps.

Any isolated burst of at most 14 frames is exactly recoverable from the following good frames under the stated minimum good-run length.

Recovery comes approximately 280 ms late.

#### Construction B — low-rate history redundancy

A 4 kbps representation requires ten bytes per 20 ms frame.

Fourteen historical representations require 140 bytes. An 8 kbps primary representation requires 20 bytes.

\[
140+20+4=164\text{ B}\le168\text{ B}.
\]

The wire budget accommodates the representation sizes. The resulting quality depends on an actual codec.

At the dossier's stated sub-32-kbps DRED budget, 32 kbps corresponds to 80 bytes per frame, leaving 84 bytes after the four-byte header for other content.

These calculations establish serious redundancy capacity.

### The causal limitation

During an erasure burst, a future packet carrying redundancy cannot repair speech already played.

For two possible current speech frames with identical source history but different current samples, a causal encoder has transmitted identical past packets. If the current packet is erased and no packet encoding that frame arrives before its deadline, a receiver cannot guarantee the correct frame for both possibilities.

DRED cannot evade this causality condition.

Consequently, the dossier overstates forward redundancy as a complete killer of the zero-lookahead question. It remains an essential quality and recovery comparator.

## 3. Discriminating experiment and hidden flaws

The strongest actual zero-lookahead competitor is **cached authentic-state repair combined with classical pitch and phase resynchronization against the last played samples**.

It explicitly handles both authentic historical evidence and waveform continuity.

The proposed A/B interaction is weak causal evidence. Channel A makes useful delayed evidence available, and Channel B removes it. Almost any algorithm exploiting authentic delayed packets should show that interaction.

A stronger intervention would:

1. Fix the current missing frame, authentic observations, channel history and delayed-packet arrival time.
2. Randomize only the previously played concealment trajectory.
3. Independently evaluate the effect on future waveform prediction and boundary continuity.
4. Compare learned dual-history conditioning against cached replay with explicit classical phase alignment.

There is another issue with

\[
L_3=.35D_{\rm wave}+.45D_{\rm spec}+.20B_{\rm boundary}.
\]

The weights sum to one, but the scales are unspecified. A receiver can improve the boundary term mechanically by matching previously synthesized audio. This need not improve authentic-speech reconstruction.

Separate the three components and evaluate perceptual or intelligibility outcomes.

The four-step replay lower bound applies to repeatedly executing the stated full generator. It does not exclude optimized recurrent-state updates, fused inference or cached rollback.

**Phase-4 assessment:** the speech corpus, competitive pretrained concealment model, DRED integration and required audio tooling are not established as locally ready. A genuinely matched study exceeds the credible screening budget.

**Decision:** DEFER. The played-versus-authentic history conflict is scientifically interesting. The proposed temporal interaction does not yet isolate it.

---

# Blind-7 — Sub-frame lexical instability

**Verdict — KILL · 18/40**

## 1. Independent quantitative audit

At the proposed 320-sample hop,

\[
320/16000=20\text{ ms}.
\]

The offset set corresponds to

\[
0,2.5,5,7.5,10,12.5,15,17.5\text{ ms}.
\]

Eight offsets require exactly three signaling bits.

The claimed bit count is correct under the assumed tokenizer structure.

\[
70(2)(10)+3=\boxed{1403\text{ bits}}.
\]

Seventy frames imply 22,400 samples, or 1.4 seconds. The proposal must specify its padding and actual emitted token count.

A 1,403-bit message over this buffer corresponds to approximately 1,002.14 bps.

The underlying codec hop, codebook size and padding behavior require model-specific confirmation.

### The flip statistic is easily inflated

Suppose each offset independently yields an error with probability \(e\). The probability of finding both correct and incorrect outputs among eight offsets is

\[
P_{\rm flip}=1-(1-e)^8-e^8.
\]

At only \(e=.015\),

\[
P_{\rm flip}=.1138855.
\]

Thus an eight-offset flip rate exceeding 10% can arise from a very small per-offset error rate under this illustrative null.

Actual offset outcomes will be correlated, but the calculation demonstrates why the proposed threshold alone is uninformative.

Report pairwise disagreement, conditional error transitions, oracle selection gain and deployable selector gain separately.

## 2. Deadliest killer baseline

**A six-bit encoder-side word classifier.**

For 35 labels,

\[
\lceil\log_2 35\rceil=6.
\]

It can be added to the original 1,400-bit audio representation:

\[
1400+6=1406\le1408.
\]

The receiver can retain the ordinary fixed-alignment audio and receive an explicit recognized lexical label inside the proposed envelope.

Ground-truth labels would be an oracle. A held-out source-side classifier is a legitimate competitor.

This is particularly damaging because the entire communication task is a single closed-vocabulary classification decision.

## 3. Discriminating experiment and hidden flaws

### Ordinary stride aliasing is the leading explanation

For encoder \(E\), decoder \(D\) and shift \(S_\delta\), evaluate

\[
\epsilon_\delta=
\left\|S_{-\delta}D(E(S_\delta x))-D(E(x))\right\|.
\]

A strided continuous encoder can already have substantial \(\epsilon_\delta\) before any discrete quantization.

The proposed Layer-1 conclusion requires a factorial intervention with:

- Original stride versus an appropriately trained antialiased encoder.
- Continuous latent versus hard quantization.
- First-stage versus final-stage softening.
- Recomputed downstream residuals under every modified first-stage code.

Merely replacing hard quantization with correlated continuous noise does not preserve the signal-dependent geometry of the residual quantizer.

Layer-1 interventions also naturally affect every subsequent residual stage, so larger effects can occur without a special lexical amplification mechanism.

### Further confounders

- Zero padding and cropping can create edge artifacts.
- ASR instability may arise in the evaluator's own strided front end.
- Eight-candidate search can overfit a reference ASR system.
- Consonant and vowel word groups require pre-registration and adjustment for baseline difficulty.
- WER on isolated one-word inputs is effectively classification error.
- A trained substitute codec would change the scientific object under investigation.

The missing pretrained codec packages and supporting audio stack make the full matched study under-resourced.

**Decision:** KILL. A viable future version would require open-vocabulary speech, genuine waveform communication value and separation of continuous stride effects from quantizer effects.

---

# Cross-candidate assessment

| Candidate | Analytical core | What survives hostile review |
|---|---|---|
| Blind-1 | Correct | Value of causal channel information under genuine irreversible compute specialization |
| Blind-2 | Bit count correct | Directed mechanistic transplantation as an interpretability experiment |
| Blind-3 | Correct lower bound | Sound database certification, with claimed coding novelty defeated |
| Blind-4 | Correct with rank qualifications | Inside-loop versus final-only constraint enforcement |
| Blind-5 | Exact | Finite-sample empirical coupling as a controlled generative intervention |
| Blind-6 | Mostly correct | Causal conflict between authentic history and irrevocable playback |
| Blind-7 | Conditional bit count correct | Measurement of tokenizer shift sensitivity |

## Final selection

**No candidate passes the advancement threshold.** Consequently, no Phase-4 PASS/KILL protocol is activated this round.

The three most promising directions for reconsideration are:

1. **Blind-5** — establish source-specific relational improvement against a direct prefix classifier and a paid semantic side channel.
2. **Blind-4** — repair the projection theorem and demonstrate a functioning seismic training and evaluation pipeline.
3. **Blind-6** — isolate played-history dependence while holding authentic repair opportunities fixed.

Blind-3 receives the strongest mathematical rejection. Its claimed mixed-density advantage is defeated by explicit classical constructions at exactly the proposed forward packet budget, including a construction preserving exact recovery from any two packets.

The central Cycle-4 requirement remains unmet across the slate. A real neural receiver, a hard deadline or a certified output is valuable only when the claimed mechanism survives the strongest information-matched and resource-matched alternative.