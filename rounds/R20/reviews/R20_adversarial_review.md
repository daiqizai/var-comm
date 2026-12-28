# R20-REV — Independent hostile scientific review

**Cycle 5 · Round 4 · Concentrated Real-Neural Challenge**

Review restricted exclusively to the pasted dossier. No repository access, dataset access, commands, experiments, or external literature verification were performed. The cited literature and pretrained-model availability are therefore treated as dossier assertions.

## Executive verdict

| Challenge | Novelty | Mechanistic cleanliness | Hostile-baseline survival | Feasibility & PhD value | Total | Verdict |
|---|---:|---:|---:|---:|---:|---|
| C1 — Neural RVQ search paradox | 5/10 | 8/10 | 5/10 | 8/10 | **26/40** | **`ADVANCE`** |
| C2 — VAR cross-scale conditioning | 5/10 | 4/10 | 3/10 | 5/10 | **17/40** | **`REVISE_GATES`** |

**Authorize one narrowly scoped experiment.**

- C1 receives a maximum of **12.00 A800 GPU-min**, subject to six conjunctive sequential gates.
- C2 receives **0.00 GPU-min** under its current protocol.
- Maximum authorized expenditure is **12.00 GPU-min**, leaving at least **304.95 GPU-min** using the dossier's stated minute balance.
- **0/17 locked confirmation holdouts may be touched.** Neither challenge's newly reserved confirmation partition may be opened either.

The strongest potential result is a practically significant, decoder-robust intelligibility penalty at the officially supported 1.5 kbps EnCodec prefix, accompanied by a measurable full-rate reconstruction gain and a competitive zero-overhead remedy.

---

# Challenge-1 — The Better Search Paradox

## 1. Simplest alternative explanation

### 1.1 The one-stage latent paradox is almost tautological

Let

\[
D_j(\mathbf c)=\left\|z-\sum_{\ell=1}^j c_\ell\right\|^2.
\]

Greedy RVQ selects

\[
g_1\in\arg\min_{a\in Q_1}\|z-a\|^2.
\]

Consequently, for **every** joint-search solution \(b\),

\[
D_1(b)\ge D_1(g).
\]

Except for ties, every changed first-stage assignment necessarily worsens first-stage latent distortion.

This observation requires no neural network, special geometry, erasure channel, or semantic communication argument. It follows directly from nearest-neighbor quantization.

**A paper whose principal result is improved final MSE accompanied by worse \(k=1\) MSE should be killed.**

The \(k=2\) comparison is substantially more interesting because ordinary two-stage greedy encoding need not minimize the two-stage objective. Joint search can improve both \(D_2\) and \(D_4\).

The primary experiment must therefore use:

\[
\boxed{K=4,\quad k=2,\quad B=16.}
\]

The \(k=1\) condition is diagnostic. The \(K=8\) condition is a subsequent replication opportunity.

### 1.2 Classical successive-refinement failure

The broader phenomenon is familiar from:

- Successive refinement and embedded source coding.
- Tree-structured and multistage vector quantization.
- Greedy versus look-ahead search.
- Expected-distortion optimization under imperfect reception.
- Different reconstruction objectives at different truncation depths.

A final-depth optimizer has no obligation to preserve intermediate reconstructions. The proposed prefix-aware objective is the elementary expected-distortion solution under the stated two-outcome channel.

Novelty requires demonstrating that this classical conflict becomes **material, reproducible semantic damage in a frozen real neural codec**, survives reasonable receiver adaptation, and admits a useful design intervention.

### 1.3 Hidden explanations capable of destroying the result

| Alternative explanation | Fatal observation |
|---|---|
| First-stage nearest-neighbor optimality | Only \(k=1\) latent MSE deteriorates |
| Decoder distribution shift | Adapted prefix decoder eliminates the WER gap |
| Unsupported operating point | Damage exists only at 0.75 kbps |
| Search-objective mismatch | Full latent MSE improves while full waveform reconstruction deteriorates |
| ASR decoder instability | WER penalty disappears under stronger Whisper decoding |
| Approximate-search artifact | Different pruning rules or exact two-stage optimization remove the effect |
| Concentrated speaker sensitivity | A few speakers account for most of the degradation |
| Artificial channel model | Effect disappears under actual packetwise reconstruction |
| Trivial engineering remedy | Greedy-prefix locking delivers essentially the entire benefit |
| Codeword permutation without meaningful distortion | Numerous assignment changes produce negligible acoustic differences |

The decisive threat is that EnCodec's decoder has learned the statistics of greedy RVQ prefixes. Joint beam-search prefixes may simply be unfamiliar inputs to that decoder.

That would establish a compatibility problem. It would provide considerably weaker evidence of irrecoverable semantic information loss.

---

## 2. Exact mathematical and engineering audit

### 2.1 Wire arithmetic

At 24,000 samples/s and 75 latent frames/s,

\[
24{,}000/75=320
\]

samples per latent frame, or \(13.\overline3\) ms.

Each 1,024-entry codebook requires exactly 10 fixed-length bits per index.

| Depth | Bits/frame | Nominal bits/s | Bits/10-frame packet | Byte-aligned packet |
|---|---:|---:|---:|---:|
| 1 | 10 | 750 | 100 | 13 B |
| 2 | 20 | 1,500 | 200 | 25 B |
| 4 | 40 | 3,000 | 400 | 50 B |
| 8 | 80 | 6,000 | 800 | 100 B |

The nominal arithmetic is correct.

However:

1. A 10-frame packet lasts \(133.\overline3\) ms.
2. A separately packed \(k=1\) base requires 13 bytes. Its \(K=4\) refinement requires 38 bytes. Together these consume 51 bytes, exceeding the nominal 50-byte contract.
3. The corresponding \(K=8,k=1\) split requires 101 bytes.
4. The \(K=4,k=2\) split is exactly 25 B + 25 B.
5. Sequence numbers, headers, FEC, source lengths, final partial packets, padding and any normalization side information require consistent accounting.
6. The 0.75 kbps condition is outside the stated standard low-rate operating points. The 1.5 and 3.0 kbps native EnCodec paths are mandatory controls.

The recommended primary condition avoids the byte-alignment defect.

The claimed 25,000–35,000 DEV frames correspond to approximately 333–467 seconds of speech. This is plausible given 96 utterances of 2.5–8.5 seconds, but the duration limits alone permit approximately 18,000–61,200 frames.

Report actual encoded lengths and actual payload volume.

### 2.2 Codebook geometry does not establish the claimed phenomenon

The reported ratio

\[
7.83/66.51=0.1177
\]

is a ratio of codebook-level mean norms.

It is neither

\[
\mathbb E\left[\frac{\|c_2\|}{\|c_1\|}\right]
\]

nor a statistic of the codewords actually selected on speech frames.

The reported extrema give loose triangle bounds:

\[
\left\|\sum_{j=2}^{4}c_j\right\|
\le53.23+47.30+46.84
=\boxed{147.37}.
\]

Using the reported upper envelope for stages 5–8,

\[
\left\|\sum_{j=2}^{8}c_j\right\|
\le147.37+4(58.2)
=\boxed{380.17}.
\]

These bounds are consistent with substantial movement. They establish essentially nothing about its probability.

The relevant quantity is the directional geometry of the active Voronoi boundary.

For greedy codeword \(a\), competing codeword \(b\), and refinement sum \(t\), define

\[
\delta_{ab}(z)=\|z-b\|^2-\|z-a\|^2\ge0.
\]

Then

\[
\delta_{ab}(z-t)
=\delta_{ab}(z)-2t^\top(a-b).
\]

For an exact joint optimum choosing \(b\), holding its refinement sum fixed implies

\[
2t^\top(a-b)\ge\delta_{ab}(z).
\]

The corresponding boundary distance is

\[
m_{ab}(z)=\frac{\delta_{ab}(z)}{2\|a-b\|}.
\]

Even a tiny refinement can change the optimum near a boundary. A large refinement pointing in an irrelevant direction can accomplish nothing.

**Mandatory additional diagnostics**

- Selected-codeword norm distributions, weighted by actual frame frequency.
- Greedy nearest/second-nearest margins.
- Alternative-codeword boundary distances.
- Refinement projections onto the relevant boundary normals.
- First-stage flip rate and complete two-stage prefix flip rate separately.
- Conditional distortion changes on flipped and unchanged frames.
- Frequency of changed assignments having effectively zero distortion change.
- Frames where beam search loses to greedy at the final depth.

The boundary inequality is a necessary condition for an exact joint optimum. Approximate beam search can violate it.

### 2.3 Beam-search complexity

For a standard beam retaining \(B\) partial paths after each stage, with all 1,024 children evaluated per retained parent, candidate evaluations per frame are

\[
N(K,B)=1024[1+(K-1)B].
\]

| Width | \(K=4\) | \(K=8\) | Relative cost at \(K=4\) |
|---|---:|---:|---:|
| 1 | 4,096 | 8,192 | 1.00× |
| 4 | 13,312 | 29,696 | 3.25× |
| 16 | 50,176 | 115,712 | 12.25× |
| 64 | 197,632 | 459,776 | 48.25× |

At 30,000 frames, \(K=8,B=64\) requires approximately **13.79 billion candidate scores**.

Naively evaluating 128-dimensional distances requires approximately \(3.53\times10^{12}\) floating-point operations for dot products alone. Materializing all those scores in FP32 simultaneously would require roughly 55 GB.

The practical bottlenecks include top-\(B\) selection, memory traffic, tensor gathering, intermediate residual storage and kernel-launch overhead.

Requirements:

- Chunk frames.
- Avoid materializing candidate residual vectors of shape `[frames, B, 1024, 128]`.
- Use squared-norm expansions and matrix multiplication.
- Preserve deterministic tie-breaking.
- Count actual expansions and measure elapsed GPU time.
- Reuse intermediate beam states across depth diagnostics where legitimate.

A wider beam is not mathematically guaranteed to improve terminal distortion under ordinary partial-path pruning. A greedy path can disappear from the beam. Report unconstrained beam results and a greedy-incumbent safeguard separately.

### 2.4 Exact two-stage search is indispensable

For codewords \(a\in Q_1,b\in Q_2\),

\[
\|z-a-b\|^2
=\|z-a\|^2+\|b\|^2-2z^\top b+2a^\top b.
\]

The \(1024\times1024\) cross-codebook Gram matrix is fixed and cacheable.

Exact two-stage search requires \(1,048,576\) candidate pairs per frame, or approximately 31.46 billion pairs for 30,000 frames. A chunked implementation is feasible as a targeted diagnostic, with a substantially different computational budget from \(B=16\).

It supplies the true reference

\[
D_2^\star\le D_2(g),\quad D_2^\star\le D_2(b).
\]

Always report the excess distortion over this reference on a predetermined diagnostic subset.

### 2.5 The proposed base lock is insufficient

Locking only \(Q_1\) does **not** protect a \(k=2\) prefix.

The mandatory baseline is to freeze both greedy \(Q_1,Q_2\), then search the remaining stages.

For \(K=4,k=2\), a locked-prefix search of width 46 requires

\[
1024(1+1+1+46)=50{,}176
\]

candidate scores per frame.

This is exactly the nominal candidate budget of ordinary \(K=4,B=16\).

An equally dangerous competitor searches the first two stages with width 46, retains the best pair, and encodes stages three and four greedily. Its candidate count is also 50,176.

Both are simpler than the proposed adaptive solution.

### 2.6 Channel and UEP inconsistency

Under the stated assumption that base layers arrive perfectly, applying Reed–Solomon redundancy to those base layers has no benefit.

This is a serious error in the proposed hostile baseline.

Two separate contracts are needed:

1. **Guaranteed base delivery.** Compare alternative allocations of the remaining 25 bytes to refinement data, refinement protection, or cross-packet redundancy.
2. **Ordinary packet erasure.** Permit base loss, specify the packet-loss process, protection block length, interleaving, latency, parity overhead, and concealment strategy.

For the guaranteed-base contract, the expected latent distortion is exactly

\[
\mathbb E[D]=(1-q)D_K+qD_k
\]

under the stated two-outcome marginal erasure probability.

Consequently, setting \(\alpha=q\) is the obvious expected-MSE solution. It supplies little methodological novelty by itself.

For utterance-level random truncation, the expected endpoint WER can also be obtained by mixing endpoint error counts under the appropriate averaging convention.

Actual packetwise waveform reconstruction is different. Decoder context and ASR nonlinearity can produce boundary artifacts that endpoint mixtures cannot predict.

The dossier's unspecified “bursty” process is insufficient for reproducibility.

---

## 3. Deadliest baselines, ranked

| Rank | Baseline | Why it can kill the claim |
|---|---|---|
| 1 | Greedy \(Q_1,Q_2\) locked, suffix beam 46 | Exact prefix preservation at equal candidate count |
| 2 | Native EnCodec 1.5 and 3.0 kbps | Detects custom encoder or unsupported-prefix artifacts |
| 3 | Search first two stages with width 46, greedy suffix | Potentially improves both endpoints at equal search cost |
| 4 | Arm-specific ridge and small MLP prefix reconstruction | Tests whether calibration recovers the apparent semantic loss |
| 5 | Prefix-aware beam with \(\alpha=q\) | Elementary zero-bit expected-distortion remedy |
| 6 | Exact two-stage pair search | Separates greedy approximation from genuine prefix conflict |
| 7 | Whisper beam decoding and an independently adapted ASR | Detects evaluator dependence |
| 8 | Greedy plus properly specified refinement FEC/UEP | Tests communication utility under an actual loss contract |
| 9 | Greedy-incumbent beam and coordinate refinement | Detects avoidable approximate-search failures |
| 10 | Decoder trained or calibrated under mixed truncation depths | Tests whether a conventional robust receiver removes the effect |

A Whisper fine-tuning experiment must use only authorized FIT data or an independently available appropriate training split. It is inappropriate to use DEV errors for ASR adaptation.

A ridge probe alone cannot establish irreversible semantic loss. It is a low-cost falsification test.

---

## 4. Authorized C1 experiment — strict `S1..S6`

### Fixed preregistration

| Parameter | Fixed value |
|---|---|
| Primary depth | \(K=4,\ k=2\) |
| Joint search | \(B=16\) |
| Prefix-aware search | \(B=16,\ \alpha=0.5\) |
| Primary channel | \(q=0.5\), 10-frame packets |
| Primary dataset | All 16 DEV speakers, six preassigned utterances each |
| FIT | Eight FIT speakers only |
| Independent unit | Speaker |
| Primary recognition metric | Speaker-macro WER |
| Reconstruction metric | Speaker-macro utterance SI-SDR |
| Latent metric | Speaker-macro relative changes in frame-mean squared error |
| Random seeds | 200501, 200502 |
| Maximum elapsed allocated GPU time | 720 seconds |
| Confirmation access | Zero |

Use the predetermined speaker and utterance manifests. If no immutable assignment exists, stop before loading audio.

Define arms:

- \(G\): native greedy.
- \(J\): ordinary joint beam 16.
- \(P\): prefix-aware beam 16.
- \(L\): greedy two-stage prefix locked, suffix beam 46.
- \(E\): first-two-stage beam 46, greedy suffix.

For prefix-aware pruning, use \(D_j\) through stage two and \(0.5D_2+0.5D_j\) thereafter.

Calculate all endpoint comparisons using the same encoded latents, decoder, reference crops, normalization, ASR settings and transcripts.

For waveform metrics, decode each complete assembled utterance, including packet losses. Do not independently decode packets.

**Every condition within every gate is conjunctive. Stop immediately at the first failed gate.** The numerical thresholds below are proposed minimum practical effects for screening, chosen independently of observed results.

### S1 — Implementation and native-codec validity

**Cumulative deadline: 120 s.**

Require:

- Exactly 16 DEV speakers and 96 utterances.
- Zero FIT/DEV speaker overlap, checked using permitted split metadata.
- Exact custom \(B=1\) index agreement with native greedy encoding at 1.5 and 3.0 kbps, after deterministic tie handling.
- Maximum absolute difference between custom and native reconstructed waveforms \(\le10^{-4}\) on the same inputs.
- Native full-depth and prefix packet payloads of exactly 50 B and 25 B per complete packet.
- Successful numerical comparison of exact two-stage search against a direct implementation on 32 predetermined frames, with relative objective discrepancy \(\le10^{-5}\).
- Native \(k=2\) indices equal the initial two indices of the native \(K=4\) encoding.

**Kill on any failure.** Implementation failures should be recorded separately from scientific null results.

### S2 — Real geometry and nontrivial prefix conflict

**Cumulative deadline: 240 s.**

For each speaker \(s\), compute

\[
F_s=100\frac{D_{4,G,s}-D_{4,J,s}}{D_{4,G,s}},
\]

\[
H_s=100\frac{D_{2,J,s}-D_{2,G,s}}{D_{2,G,s}}.
\]

Require:

- Mean \(F_s\ge2.0\%\).
- Mean \(H_s\ge2.0\%\).
- At least 12/16 speakers have \(F_s>0\) and \(H_s>0\).
- At least 5.0% of DEV frames change the complete two-stage prefix.
- Report the actual first-stage flip rate without imposing a first-stage threshold.
- Compute exact two-stage reference distortion on 32 systematically selected frames per DEV speaker, 512 frames total.
- Report geometry diagnostics for widths 4, 16 and 64 at \(K=4\), with widths 4 and 64 permitted on that fixed 512-frame diagnostic subset.

**Kill if the result exists only at \(k=1\), or if better search fails to produce material two-stage conflict.**

### S3 — Audible reconstruction trade-off

**Cumulative deadline: 320 s.**

Require:

\[
\overline{\mathrm{SI\!-\!SDR}_{4,J}
-\mathrm{SI\!-\!SDR}_{4,G}}\ge0.20\ {\rm dB},
\]

\[
\overline{\mathrm{SI\!-\!SDR}_{2,G}
-\mathrm{SI\!-\!SDR}_{2,J}}\ge0.30\ {\rm dB}.
\]

Additionally:

- At least 12/16 speakers exhibit the positive full-depth change.
- At least 12/16 exhibit the negative prefix change.
- No utterance-specific realignment or metric-dependent cropping is permitted.

**Kill if the full-depth gain remains confined to latent MSE.**

### S4 — Actual intelligibility damage

**Cumulative deadline: 490 s.**

Use frozen Whisper-small.en, English transcription, temperature zero, beam width five, identical text normalization and no previous-utterance conditioning. Disable stochastic fallback.

Define WER per speaker by pooled edit counts divided by pooled reference words, then average speakers equally.

Require:

| Quantity | Pass threshold |
|---|---:|
| Clean-audio macro WER | \(\le5.0\%\) |
| Native greedy 1.5 kbps macro WER | \(\le20.0\%\) |
| \(WER_{2,J}-WER_{2,G}\) | \(\ge2.0\) percentage points |
| Relative prefix WER increase | \(\ge15\%\) |
| \(WER_{4,J}-WER_{4,G}\) | \(\le0.5\) percentage points |
| Speakers with strictly worse joint prefix WER | \(\ge12/16\) |
| Minimum leave-one-speaker-out prefix WER increase | \(\ge1.0\) percentage point |

For a zero greedy prefix WER, apply the absolute criterion and treat a positive joint WER as passing the relative criterion.

Twelve strictly adverse speaker outcomes out of sixteen correspond to a one-sided sign-test probability of approximately 0.0384 under the symmetric independent null when all outcomes are non-ties. This is screening evidence only.

**Kill if the WER effect is negligible, unstable, or concentrated in one speaker.**

### S5 — Receiver adaptation attack

**Cumulative deadline: 610 s.**

Fit separate, capacity-matched prefix reconstruction probes for \(G\) and \(J\), using only the eight FIT speakers.

Use a centered affine ridge map from the 128-dimensional prefix reconstruction to the original encoder latent. Fix

\[
\lambda=10^{-3}\frac{\operatorname{tr}(X^\top X)}{128}.
\]

Use identical frame weighting, regularization convention and training procedures for both arms.

Require:

- The adapted joint prefix remains at least **1.0 percentage point** worse than the adapted greedy prefix.
- At least **50%** of the original adverse WER gap remains.
- At least 11/16 speakers retain strictly adverse WER differences.
- Adapted greedy WER is no more than 0.5 percentage points worse than unadapted greedy WER.
- Adapted joint prefix latent MSE remains at least 1.0% higher than adapted greedy prefix latent MSE.

**Kill if basic calibration removes the phenomenon.**

Passing this gate supports robustness to linear recalibration. A nonlinear receiver remains a mandatory subsequent attack before any irreversible-information-loss claim.

### S6 — Equal-compute competition and actual packet erasure

**Cumulative deadline: 720 s.**

Evaluate \(G,J,P,L,E\) under the specified search budgets.

Generate paired packet masks for all utterances using the two fixed seeds:

- Independent erasure with \(q=0.5\).
- Stationary two-state Markov erasure with \(P(E\mid E)=0.8\) and \(P(E\mid R)=0.2\), giving stationary erasure probability 0.5 and mean erased run length five packets.

Use both seeds for both processes. Initialize the Markov state from its stationary distribution. Preserve the base packet and erase the entire corresponding refinement packet.

Require all of the following:

1. \(J\) exceeds \(G\) by at least **0.75 WER percentage points** under each loss process, averaged over its two seeds.
2. \(P\) recovers at least **50%** of the \(J-G\) packet WER penalty under each process.
3. \(P\) retains at least **50%** of the measured full-depth SI-SDR gain of \(J\) over \(G\).
4. \(P\)'s prefix WER is within **0.5 percentage points** of \(G\).
5. Neither \(L\) nor \(E\) matches \(P\) simultaneously within **0.05 dB** on full reconstruction and **0.25 WER percentage points** on both packet-loss processes while using no more candidate evaluations.
6. Actual candidate counts and elapsed inference times are reported. Any claimed equal-compute comparison must also report measured runtime.

For condition 5, a competitor that exceeds the relevant fidelity target or achieves lower WER counts as matching it.

**Kill the methodological contribution if a simple equal-cost search allocation effectively dominates the proposed remedy.** Preserve the descriptive finding separately if S1–S5 passed.

### Execution logic

```text
start GPU allocation timer before model loading
set hard termination at 720 cumulative seconds

for gate in [S1, S2, S3, S4, S5, S6]:
    execute only the preregistered gate
    synchronize GPU
    calculate all required statistics

    if cumulative deadline exceeded:
        return BUDGET_STOP

    if any required condition fails:
        return KILL_STOP at this gate

return DEV_SURVIVOR_ONLY
```

The proposed deadlines are expenditure limits, not predictions of A800 throughput. In particular, Whisper decoding across the packetized arms could exhaust the budget. A timeout produces `BUDGET_STOP`, never a scientific pass or an inferred null result.

No reruns with relaxed thresholds, favorable channel seeds, alternative primary depths, selected speakers or wider budget are authorized.

### C1 final verdict

**`ADVANCE` — 26/40.**

The claim deserves one bounded attempt because the official 1.5 kbps prefix presents a genuinely empirical question. The first-stage mathematical observation carries almost no scientific weight.

Even a six-gate survivor would require subsequent nonlinear decoder adaptation, independent ASR evaluation, stronger coding controls and \(K=8\) replication before supporting a PhD-level contribution.

---

# Challenge-2 — VAR Cross-Scale Conditioning Drift

## 1. Simplest alternative explanation

The proposed mechanism has at least three entirely classical explanations.

### 1.1 Posterior sampling is a poor squared-error estimator

Let \(X=e_V\) denote the unknown scale-8 embedding under the restricted distribution, with mean \(\mu\) and covariance \(\Sigma\).

For any deterministic estimate \(a\),

\[
\mathbb E\|X-a\|^2
=\operatorname{tr}(\Sigma)+\|\mu-a\|^2.
\]

For an independent posterior sample \(X'\),

\[
\mathbb E\|X-X'\|^2=2\operatorname{tr}(\Sigma).
\]

The posterior mean achieves

\[
\mathbb E\|X-\mu\|^2=\operatorname{tr}(\Sigma).
\]

Thus posterior sampling incurs exactly twice the conditional embedding MSE of the posterior mean under a correctly specified distribution.

Furthermore,

\[
\arg\min_{u\in C}\mathbb E\|X-e_u\|^2
=\arg\min_{u\in C}\|e_u-\mu\|^2.
\]

The proposed nearest-to-mean representative is precisely the Bayes-optimal discrete estimator for squared embedding error.

Calling it a medoid obscures the fact that this is a standard posterior decision rule. It is a weighted squared-distance representative. An ordinary unweighted medoid generally differs.

A deterministic posterior representative outperforming a posterior sample is therefore unsurprising.

The interesting question is whether it improves **future predictive distributions or perceptual reconstruction beyond standard posterior estimation, consistent-state decoding, and better bit allocation**.

### 1.2 Generator self-consistency

A frozen generator can assign higher likelihood to its own preferred continuation after receiving a more typical conditioning input.

Such a result can arise even when that conditioning input decreases fidelity to the source photograph.

True future-token NLL avoids dependence on an external image evaluator, but it remains a model-dependent scoring rule.

Calling it fully evaluator-free overstates the case.

### 1.3 Artificial internal-state inconsistency

The proposed intervention A can create precisely the inconsistency it claims to diagnose.

For a standard residual multiscale tokenizer, the accumulated reconstruction and next transformer input are coupled quantities. Changing only the next input can place the model in a state unavailable under ordinary training or decoding.

A measurable response to that artificial state is evidence of sensitivity. It does not automatically establish naturally occurring conditioning drift.

This is the central unresolved defect.

---

## 2. Exact mathematical and engineering audit

### 2.1 Scale and bit arithmetic

For the stated grid sequence

\[
(1,2,3,4,5,6,8,10,13,16),
\]

the first six scales contain

\[
1+4+9+16+25+36=91
\]

tokens.

The scale-8 grid contains 64 tokens.

The remaining scales contain

\[
100+169+256=525
\]

tokens.

The complete representation contains

\[
91+64+525=680
\]

tokens.

With a 4,096-entry vocabulary,

\[
\log_2 4096=12.
\]

| Representation | Exact bits | Minimum whole bytes |
|---|---:|---:|
| Scales 1–6 | 1,092 | 137 |
| Scale-8 cluster IDs | 256 | 32 |
| Combined cluster representation | **1,348** | **169** |
| Prefix plus 21 exact scale-8 tokens | 1,344 | 168 |
| Prefix plus 22 exact tokens | 1,356 | 170 |
| Exact scales through grid 8 | 1,860 | 233 |
| Entire 680-token representation | 8,160 | 1,020 |

The arithmetic defect is explicit:

\[
\boxed{1348/8=168.5\text{ bytes}.}
\]

**The claimed 168-byte method does not fit into 168 bytes.**

Two valid alternatives exist:

- A precise 1,348-bit protocol with shared bit packing.
- A 169-byte protocol with 1,352 available physical bits.
- For an exact 168-byte comparison, redesign the method to use at most 1,344 bits.

For example, sending only 63 four-bit cluster IDs, with the omitted position deterministically specified, consumes exactly 1,344 bits.

The proposed 1,348-bit payload corresponds to approximately

\[
0.020569\ \text{bits/pixel}
\]

at \(256\times256\).

JPEG/WebP competitors must receive the same operational byte budget, including mandatory headers and any per-image side information.

### 2.2 Arithmetic coding is potentially devastating

If exact scales 1–6 can be encoded in \(L_{1:6}\) actual bits, the number of remaining exact scale-8 tokens under the original bit contract is

\[
n_8=\min\left(64,
\left\lfloor\frac{1348-L_{1:6}}{12}\right\rfloor
\right).
\]

| Actual prefix length | Exact scale-8 tokens affordable |
|---:|---:|
| 1,092 bits | 21 |
| 1,084 bits | 22 |
| 988 bits | 30 |
| 868 bits | 40 |
| 748 bits | 50 |
| 580 bits | 64 |

Encoding all 91 prefix tokens at an average of approximately 6.374 bits/token would free enough bits for exact transmission of the entire scale-8 grid, assuming other overhead is already included.

Whether this is attainable is empirical. The threshold is sufficiently consequential to make the baseline mandatory.

The reverse consideration is equally important. Cluster IDs need not cost four bits on average when their predictive probabilities are highly uneven.

For cluster \(C\),

\[
P_\theta(C\mid x)=\sum_{v\in C}p_\theta(v\mid x).
\]

An arithmetic-coded cluster representation might also outperform fixed-width coding.

Both sides deserve entropy coding under identical constraints:

- Actual serialized output length.
- Identical shared-model assumptions.
- Deterministic probability quantization and CDFs.
- Termination and framing overhead.
- A defined overflow/fallback policy.
- A hard per-image cap or an explicitly shared average-rate contract.

Ideal negative log probability alone is insufficient.

### 2.3 `get_next_autoregressive_input` — the decisive implementation issue

The exact local implementation was not inspected. The following audit identifies the behavior that must be verified against the installed implementation before an experiment is accepted.

Under the usual VAR residual-scale construction, write the accumulator after grid six as \(F_6\). For a scale-8 embedding grid \(h\), define

\[
R_8(h)=\Phi_8(U_{8\rightarrow16}(h)),
\]

where \(U\) performs the implementation's interpolation and \(\Phi_8\) denotes its residual transformation.

The ordinary transition is structurally

\[
F_8(h)=F_6+R_8(h),
\]

\[
X_{10}(h)=A_{16\rightarrow10}(F_8(h)),
\]

with \(A\) the appropriate pooling/interpolation operation. Transformer embedding, positional encoding and level encoding follow.

The relevant input is a transformed **accumulated reconstruction**, rather than simply the isolated scale-8 token embedding.

#### Correct isolation requires two independently constructed states

Let \(v\) denote the emitted restricted sample and \(m\) the alternative representative.

Construct

\[
F_8^{v}=F_6+R_8(e_v),
\]

\[
F_8^{m}=F_6+R_8(e_m).
\]

Compute

\[
X_{10}^{v}=A(F_8^{v}),\qquad
X_{10}^{m}=A(F_8^{m}).
\]

The proposed switched arm uses

\[
(F_{\mathrm{decode}},X_{10})=(F_8^{v},X_{10}^{m}).
\]

The natural consistent arms are

\[
(F_8^{v},X_{10}^{v}),\qquad
(F_8^{m},X_{10}^{m}).
\]

That gives the following mandatory factorial design.

| Emitted accumulator | Transformer input | Interpretation |
|---|---|---|
| \(F_8^v\) | \(X_{10}^v\) | Natural sample |
| \(F_8^v\) | \(X_{10}^m\) | Proposed intervention |
| \(F_8^m\) | \(X_{10}^v\) | Reverse mismatch control |
| \(F_8^m\) | \(X_{10}^m\) | Natural representative |

Repeat for restricted MAP and continuous mean.

#### In-place mutation and state leakage

A residual accumulator update may operate in place. A nominal assignment to another variable need not create an independent tensor.

Required implementation checks:

- Clone \(F_6\) before constructing each branch.
- Verify distinct storage for independently mutated accumulators.
- Confirm correct grid index. Grid eight is the seventh listed scale, ordinarily zero-based stage index six.
- Invoke the same residual transformation and interpolation used by native inference.
- Reinitialize or independently preserve transformer KV caches.
- Ensure no cache contamination across alternative arms.
- Verify that disabling the intervention produces the native logits and reconstructed image.
- Compare the emitted accumulator before subsequent scale updates, rather than claiming identical final accumulators after different future tokens have been sampled.

A mistaken implementation can quietly add the scale-8 residual twice, overwrite the reference state, apply the wrong residual transform, or use stale attention keys.

Any one of these invalidates the experiment.

#### A mandatory identity exposes a redundant comparison

At scale 10, if the transformer receives identical \(X_{10}^m\), identical class conditioning and identical preceding cache states, then

\[
p_\theta(v_{10}\mid F_8^v,X_{10}^m)
=
p_\theta(v_{10}\mid F_8^m,X_{10}^m)
\]

provided the decoder accumulator has no separate direct path into that transformer computation.

Thus intervention A and consistent intervention B must yield identical scale-10 logits for the same representative.

A difference indicates another changed input, state leakage or an implementation error.

**Scale-10 NLL cannot independently establish the effect of holding the emitted accumulator fixed.**

The distinction becomes meaningful for RGB decoding and subsequent transitions.

#### The missing horizon specification

After the scale-10 prediction, two scientifically different interventions exist:

1. **One-transition intervention.** Construct subsequent inputs from the actual emitted accumulator, retaining the ordinary transformer cache history.
2. **Persistent dual-state intervention.** Continue updating separate prediction and reconstruction accumulators using the same newly generated tokens.

These have different causal interpretations and computational costs. The dossier does not specify which is intended.

Even under the first design, cache effects can persist beyond scale 10.

Both should be isolated explicitly before calling the result cross-scale drift.

### 2.4 Restricted posterior is model-relative

For every position \(i\),

\[
q_i(v)
=\frac{p_\theta(v\mid x)\mathbf1[c(v)=C_i]}
{\sum_{u:c(u)=C_i}p_\theta(u\mid x)}.
\]

This is a valid conditional distribution under the specified model.

It need not equal the true COCO posterior over the missing token conditional on received information. The pretrained generator's prior may be poorly calibrated for COCO.

Further requirements:

- Establish the within-scale factorization assumed by the product of tokenwise restricted distributions.
- Restrict in logit space before normalization.
- Use stable log-sum-exp.
- Apply temperature and truncation according to a declared ordering.
- Distinguish unrestricted full-softmax posterior sampling from top-\(p\) or top-\(k\) approximations.
- Report allowed-set posterior mass, conditional entropy, maximum conditional probability and effective support size.
- Define deterministic handling of numerical underflow.

Applying top-\(p\) globally before restricting to a cluster can yield an empty allowed support. That would change the experiment.

### 2.5 Future-token NLL has a target mismatch

Future source tokens were generated by the original VQ-VAE tokenization of the true image. Later residual tokens generally depend on the true earlier accumulator.

Once the receiver substitutes a different scale-8 embedding, those original future residual tokens may be inappropriate corrections for the substitute accumulator.

A method can therefore improve source-token NLL while worsening RGB reconstruction, or improve reconstruction while decreasing probability assigned to the original residual indices.

Required reporting:

- Original-source teacher-forced scale-10 NLL.
- Original-source teacher-forced aggregate scales 10, 13 and 16 NLL.
- Separately identified free-running RGB reconstruction.
- If technically available, a diagnostic with future residual targets recomputed from the substituted accumulator, without transmitting those diagnostic targets.

For aggregate NLL use

\[
L_{\rm future}
=\frac{100L_{10}+169L_{13}+256L_{16}}{525}.
\]

Do not average the three per-scale means equally.

Convert nats to bits through division by \(\ln2\).

A gain of \(0.01\) nats/token corresponds to approximately 1.44 bits over scale 10 or 7.57 bits over all 525 future tokens. These numbers provide useful perspective on whether a likelihood improvement is substantial.

---

## 3. Clustering and class-label edge cases

### 3.1 The FIT clustering protocol is ambiguous

There are 4,096 static shared codewords.

Running ordinary uniform k-means over these 4,096 vectors requires no FIT photographs.

If the 256 FIT images matter, the intended objective must presumably weight the codewords by observed scale-8 usage.

Those images contain only

\[
256\times64=16{,}384
\]

scale-8 occurrences, an average of four observations per vocabulary entry under a hypothetical uniform distribution.

Real usage may be dramatically more concentrated.

The experiment must specify:

- Uniform codebook clustering versus usage-weighted clustering.
- Embedding normalization and distance metric.
- Treatment of unobserved codewords.
- Pseudocounts for frequency weights.
- Deterministic initialization, clustering convergence and empty-cluster policy.
- Assignment of every vocabulary index to exactly one cluster.
- Frozen pre-shared codebook-to-cluster mapping.
- Cluster cardinality, probability mass and information content.

Sixteen clusters imply an average of 256 codewords per cluster. Individual clusters need not contain 256 members.

A learned mapping also represents shared side information. A naive four-bit assignment for 4,096 entries costs 16,384 bits, or 2,048 bytes. A preinstalled shared mapping is legitimate provided the comparison explicitly grants analogous shared parameters to other methods.

### 3.2 The displacement-matched sham is underspecified

The candidate medoid is itself a trivial exact displacement match whenever \(m\ne v\).

It must be excluded from the sham candidate set alongside \(v\).

Additional failure cases:

- \(m=v\), giving zero target displacement.
- Singleton and two-member clusters.
- A highly concentrated posterior.
- No candidate within the required displacement tolerance.
- Matching raw embedding norm while producing a different effective transformer-input displacement.

The relevant perturbation is preferably measured after the native residual transform and pooling.

Require a predetermined tolerance, report unmatched positions, and compare the true representative with the sham on exactly the same eligible positions.

Otherwise the sham can become a selected subset of easy cases.

### 3.3 Unconditional class handling

The claim that `label=1000` costs zero bits is valid only if this explicitly selects the shared null-conditioning token and the same value is used for every image.

The installed inference routine must be checked for the behavior of:

- `label_B=None`.
- Explicit null index 1000.
- Negative sentinel labels.
- Classifier-free guidance with both branches null-conditioned.
- Random class sampling.
- Native preprocessing and class embedding construction.

A randomly sampled class is different from a null class.

A sender-selected ImageNet class from 1,000 possibilities requires

\[
\lceil\log_2 1000\rceil=10
\]

bits under fixed-length coding.

Hence:

| Scheme | Bits |
|---|---:|
| Cluster method plus transmitted class | 1,358 |
| Top-21 plus transmitted class | 1,354 |
| Top-20 plus transmitted class | 1,342 |

A class inferred deterministically from shared prefix information requires zero additional bits. That is a particularly dangerous baseline.

A class extracted from the full source image must be charged unless independently available to the receiver.

---

## 4. Deadliest baselines, ranked

### 4.1 Zero-extra-bit receiver estimators

The following controls must be consistent across the accumulator and transformer state before testing mismatched interventions:

1. Restricted MAP.
2. Continuous restricted posterior mean.
3. Nearest codeword to the restricted posterior mean.
4. Restricted posterior sampling at \(T=1\).
5. Sharpened restricted sampling at \(T=0.5\).
6. Restricted top-\(p=0.9\) sampling.
7. Full prior MAP, mean and sampling without cluster information.
8. Deterministic prefix-inferred class conditioning.

Temperature zero should be implemented as deterministic MAP with explicit tie-breaking.

The continuous posterior mean is the most important estimator baseline. There is no principled reason to assume that preserving a discrete codeword at the transformer input automatically confers an advantage.

### 4.2 Posterior marginalization

For a prediction target \(Y\), the model-consistent posterior predictive distribution is

\[
p_\theta(Y\mid x,C)
=\sum_{v_8}p_\theta(Y\mid x,v_8)q(v_8\mid x,C).
\]

A single representative is a plug-in approximation.

A small Monte Carlo ensemble of restricted samples approximates this predictive distribution. For tokenwise NLL, average probabilities before taking the logarithm.

This is a stronger baseline under a declared receiver-compute allowance.

The mean embedding and mean predictive distribution are generally different because the transformer is nonlinear.

### 4.3 Sender allocation competitors

The Top-21 strategy is necessary and insufficient.

The following alternatives are equally threatening:

| Baseline | Additional position bits | Threat |
|---|---:|---|
| Top-21 predictive entropy | 0 | Exact information at ambiguous locations |
| Top-21 embedding variance | 0 | Targets expected embedding distortion |
| Top-21 transformed residual variance | 0 | Targets accumulator distortion |
| Top-21 predicted future sensitivity | 0 if computed from shared prefix | Targets the actual mechanism |
| Strided-21 | 0 | Simple spatial coverage |
| Arithmetic-coded exact prefix plus extra exact tokens | Potentially 0 | Exploits prefix redundancy |
| Arithmetic-coded cluster symbols | Potentially 0 | Removes fixed-width inefficiency |
| Hybrid exact and clustered allocation | Depends on shared rule | Can dominate either pure strategy |
| Prefix-derived deterministic class conditioning | 0 | Improves a mismatched prior |

The claim of zero position bits requires both endpoints to reproduce the exact ordering. Specify entropy precision, sorting convention, index tie-breaking and identical probability computations. A single ranking disagreement can desynchronize decoding.

### 4.4 External image compression controls

At approximately 0.0205 bpp, conventional image headers are significant.

Required controls include:

- JPEG and WebP at the actual physical byte cap, where feasible.
- Low-resolution image transmission followed by deterministic upsampling.
- Low-resolution WebP/JPEG followed by a shared learned super-resolution decoder.
- Strong learned low-rate image compression, if locally available.
- Shared generative reconstruction such as an authorized Stable Diffusion-based receiver with all transmitted conditioning charged.
- SwinJSCC or another JSCC system using a genuinely matched channel-use and channel-quality contract.

An analog JSCC channel-use count cannot simply be declared equivalent to 168 bytes. A channel model, SNR, bandwidth ratio and digital coding assumption are necessary.

If JPEG cannot produce a valid file under the selected cap, record infeasibility. Do not quietly enlarge the baseline rate, and do not treat one infeasible classical format as proof of superiority over learned compression.

---

## 5. Revised C2 gate specification — `G1..G7`

**These are requirements for resubmission. No C2 experiment is authorized in this review.**

A revised dossier should make the following conjunctive decisions executable.

| Gate | Required test | Proposed minimum pass condition |
|---|---|---|
| G1 | Physical wire and state correctness | Every payload within one frozen cap. Native identity reconstruction discrepancy \(\le10^{-5}\) in normalized pixels and FP32 scale-10 logit discrepancy \(\le10^{-4}\). Zero cache or accumulator contamination. |
| G2 | Partition and posterior validity | All 4,096 vocabulary indices assigned. Zero empty transmitted supports. Restricted probabilities normalized within \(10^{-6}\). Two independently frozen partitions. |
| G3 | Factorial causal identification | All four accumulator/input combinations evaluated. Same-input A/B scale-10 logit discrepancy \(\le10^{-4}\). Reverse mismatch and one-step versus persistent interventions separately reported. |
| G4 | Nontrivial predictive mechanism | Predesignated representative improves scale-10 NLL by \(\ge0.02\) nats/token and aggregate future NLL by \(\ge0.01\) nats/token over restricted sampling, with strict aggregate improvement on at least 80/128 photographs. |
| G5 | Classical-estimator and sham survival | Representative exceeds the strongest preregistered MAP/continuous-mean competitor by \(\ge0.005\) aggregate nats/token. At least 80% of changed positions admit a sham within 5% effective displacement. Improvement over matched sham is \(\ge0.01\) nats/token on matched support. |
| G6 | Deployable RGB benefit | Against the strongest consistent zero-bit estimator, improve LPIPS by \(\ge0.010\) and DINO cosine by \(\ge0.005\), with PSNR degradation no greater than 0.10 dB. Positive LPIPS improvement on at least 80/128 photographs. |
| G7 | Wire allocation and reproducibility | Against the strongest preregistered equal-wire sender competitor, improve LPIPS by \(\ge0.005\) and DINO cosine by \(\ge0.003\), with PSNR degradation no greater than 0.10 dB. Preserve the direction of both gains under both clustering partitions and four paired generation seeds. |

All image-level statistics must first average repeated samples within photograph. Multiple seeds do not multiply the independent sample size.

The primary representative must be declared before DEV access. Winner selection among medoid, MAP, posterior mean, temperature, guidance strength and alternative clusterings using DEV results would invalidate these thresholds.

If the intended contribution is specifically the mismatched-state intervention, its strongest comparator must include the **consistent deployment of the same representative**. Otherwise the result may be wholly attributable to ordinary posterior estimation.

### Why C2 does not receive a 12-minute authorization

The dossier currently combines:

- Two clustering variants.
- Multiple posterior estimators.
- Factorial accumulator/input interventions.
- Two intervention horizons.
- Teacher-forced and free-running generation.
- Multiple paired sampling seeds.
- Equal-rate sender baselines.
- Entropy-coded alternatives.
- External image codecs.
- LPIPS and DINO evaluation.

Even ten free-running arms over 128 photographs, four seeds and two partitions produce

\[
10\times128\times4\times2=10{,}240
\]

image reconstructions before including the remaining controls.

Completing that workload within 720 seconds requires over 14 full reconstructions per second across the entire evaluation pipeline, including all accompanying computation. The dossier supplies no measured throughput supporting this requirement.

More importantly, the intervention itself remains underidentified. An inexpensive NLL experiment could produce a visually impressive result entirely explained by an induced state inconsistency.

### C2 final verdict

**`REVISE_GATES` — 17/40.**

The posterior-estimation question is legitimate. The asserted conditioning-drift mechanism remains insufficiently isolated.

Return only after correcting the wire contract, defining the accumulator and transformer state transitions precisely, specifying the factorial controls, fixing the posterior and class-conditioning policies, and producing a credible staged compute budget.

---

# Final authorization ledger

| Item | Decision |
|---|---|
| Challenge-1 | **`ADVANCE`** |
| Challenge-2 | **`REVISE_GATES`** |
| Maximum authorized GPU expenditure | **12.00 A800 GPU-min** |
| Remaining budget after maximum expenditure | **304.95 A800 GPU-min** |
| Existing locked confirmation holdouts | **0/17 permitted** |
| LibriSpeech reserved confirmation speakers | **0/16 permitted** |
| COCO reserved confirmation photographs | **0/128 permitted** |
| Confirmation-stage advancement | **None** |

**R20-REV's bottom line:** C1 has a narrow empirical opportunity above a largely classical mathematical explanation. C2 currently risks manufacturing the conditioning mismatch it proposes to discover. Neither challenge has earned confirmation access.