# Round 41 — Independent Hostile Blind Review

**Reviewer:** R41-REV  
**Decision:** `ZERO_ADVANCE`  
**Authorization:** **0/7 ADVANCE · 3/7 DEFER · 4/7 KILL**

I find three scientifically interesting questions, but none of the seven submissions establishes sufficient residual headroom against its strongest admissible competitor to authorize an experiment.

The most consequential finding concerns **Blind-6**. Its impressive analytical improvement is reproducible, yet the entire improvement is achievable by the competing universal-representation hypothesis within the proposed mathematical model.

The strongest surviving scientific question belongs to **Blind-3**, which falls one point below the authorization threshold.

All numerical checks below were performed using in-memory `python3 -B` calculations in `/tmp`. I inspected the dossier, public documentation and relevant literature. No dataset was downloaded, no model was executed, no GPU inference or empirical CPU experiment was performed, and no files were modified.

---

# 1. Executive decision and scorecard

| Candidate | Math /10 | NonTriv /10 | Headroom /10 | Falsif /10 | Total /40 | Decision |
|---|---:|---:|---:|---:|---:|---|
| Blind-1 | 7 | 6 | 4 | 5 | **22** | DEFER |
| Blind-2 | 8 | 3 | 3 | 7 | **21** | KILL |
| Blind-3 | 9 | 7 | 4 | 7 | **27** | DEFER |
| Blind-4 | 7 | 3 | 3 | 5 | **18** | KILL |
| Blind-5 | 7 | 4 | 4 | 6 | **21** | KILL |
| Blind-6 | 9 | 4 | 2 | 7 | **22** | KILL |
| Blind-7 | 8 | 5 | 4 | 7 | **24** | DEFER |

### Decisive findings

| Candidate | Principal finding |
|---|---|
| Blind-1 | The proposed pilot cannot provide balanced coverage of 4,096 species or reliably estimate the conditional knockout distribution. |
| Blind-2 | A concrete six-frequency counterexample reverses the predicted corruption advantage. Classical ambiguity suppression and robust decoding remain lethal. |
| Blind-3 | The projection exists under appropriate support conditions, but sparse beam structure can force exact equality. Retuned fusion and marginal decoding can reproduce the apparent gain. |
| Blind-4 | December 2026 prior art directly establishes the broad causal mechanism. Natural discordance prevalence and compressed-image difficulty remain unverified. |
| Blind-5 | Signed phase contains timing information under restrictive assumptions. The proposed knockout cannot uniquely attribute improvements to cross-event waveform physics. |
| Blind-6 | The analytical proxy assigns exactly zero incremental benefit to changing semantic representation at fixed protection and recovered byte count. |
| Blind-7 | The partial-recovery probability is correct. The required conditional advantage is substantial, and balanced packetization can eliminate the intervention mathematically. |

**Interpretation of decisions**

- **DEFER** retains the underlying scientific question for substantial redesign.
- **KILL** retires the submitted mechanism and experimental justification.
- Neither decision authorizes data acquisition or experimentation.

---

# 2. Deep hostile per-candidate audit

## Blind-1 — Posterior identity and ecological side information

**Score: 22/40 — DEFER**

### 2.1.1 Independent arithmetic verification

| Quantity | Independent result | Verdict |
|---|---:|---|
| Batch packet | \(32+256(8)=2,080\) bits | Correct |
| Packet bytes | 260 | Correct |
| Species identifier | 12 bits | Correct |
| Direct batch payload | 3,072 bits | Correct |
| Unordered species pairs | 8,386,560 | Correct |
| Pair identifier | 23 bits | Correct |
| Pair plus confidence | 27 bits | Correct |
| Dossier Fano ceiling | 76.0417% | Valid, loose |

For independently uniform species, a tighter Fano calculation solves

\[
12-\frac{2080}{256}
=
h_2(P_e)+P_e\log_2(4095).
\]

Numerical inversion gives

\[
P_{\mathrm{correct}}\leq 74.5297\%.
\]

More importantly, the submitted architecture restricts each photograph to one of 256 individual messages.

During metadata outage, a fixed per-photograph decoder can output at most 256 distinct species. Consequently,

\[
P_{\mathrm{correct,outage}}
\leq \frac{256}{4096}
=\boxed{6.25\%}.
\]

This stronger bound applies to the specified scalar-message decoder under uniform species sampling. Arbitrary joint batch coding has a different bound.

With a 10% outage rate,

\[
A_{\mathrm{overall}}\leq0.9+0.1(0.0625)
=90.625\%.
\]

The advertised 55–75% overall target requires approximately **60.42–82.64% accuracy when metadata is available**, even granting optimal outage performance.

### 2.1.2 The utility function contains an unstated assumption

The actual conditional utility is

\[
U(m\mid x)=
\sum_y p(y\mid x)
\sum_z p(z\mid x,y)
\mathbf1\{g(m,z)=y\}.
\]

The dossier substitutes \(\pi(z\mid y)\) for \(p(z\mid x,y)\), implicitly requiring

\[
Z\perp X\mid Y.
\]

This is implausible for biological imagery. Seasonal appearance, life stage, habitat, subspecies, vegetation and photographic conventions can reveal geographic and temporal context conditional on species.

Removing EXIF does not remove these signals.

The utility also needs to include the outage state explicitly. Otherwise the encoder optimizes a different objective from the unconditional evaluation metric.

### 2.1.3 Can an ecological partition capture the entire gain?

Yes, for admissible data distributions.

Consider 256 bins, each containing 16 species whose ecological supports are disjoint. The receiver determines the correct species from its bin and ecological context. When the leading prediction identifies the correct bin, transmitting the identity of alternative species cannot improve the answer.

A confidence-conditioned partition can further learn different bin assignments for uncertain observations.

This is closely related to classical [functional compression through graph coloring](https://dspace.mit.edu/entities/publication/14292628-e392-4318-bb47-fd633a426476), with ecological overlap inducing confusability.

There is nevertheless genuine mathematical room for the proposed effect. I checked a three-species example with two posterior vectors,

\[
p_1=(0.55,0.40,0.05),\qquad
p_2=(0.55,0.05,0.40).
\]

Suppose either message recovers the leading species, while each message rescues only one distinct alternative when metadata is available.

| Encoder | Expected accuracy |
|---|---:|
| Intact posterior | 91.00% |
| Confidence-preserving pooled posterior | 75.25% |
| Difference | **15.75 pp** |

Thus alternative identity can matter in principle. Its frequency under actual ecological overlap and BioCLIP errors remains unknown.

For a fixed decoder, let \(T\) contain the leading class and the sorted confidence spectrum. A useful upper bound is

\[
\Delta_{\mathrm{identity}}
\leq
\mathbb E\left[
\operatorname{TV}\left(
p(\cdot\mid X),
\mathbb E[p(\cdot\mid X)\mid T]
\right)\right]
\]

under the dossier's fixed ecological channel model. No estimate of this quantity is provided.

### 2.1.4 The pilot is statistically underspecified

The [iNaturalist metadata documentation](https://github.com/inaturalist/inaturalist-open-data/tree/main/Metadata) supports the proposed observer, taxonomy, licensing and date filters. The [BioCLIP 2 model card](https://huggingface.co/imageomics/bioclip-2) confirms the ViT-L/14 architecture.

The proposed sample size remains a structural problem.

| Calculation | Result |
|---|---:|
| Photographs per species for 2,048 photographs | 0.5 |
| Expected distinct species under independent uniform sampling | 1,611.80 |
| Minimum photographs for one example per species | 4,096 |
| Photographs for ten training examples and one test example per species | 45,056 |
| Number of packets in the proposed pilot | 8 |
| Probability of zero outages across eight independent packets | 43.05% |

A 2,048-image sample can be drawn from a 4,096-species inventory. It cannot provide equal positive coverage of every species.

The problem becomes more severe for the knockout. Matching observations by predicted species and a continuous sorted vector of 4,096 probabilities requires a specified estimator, substantial pooling, or a trained conditional model.

Exact matches will generally be absent.

The GPU requirement alone is not demonstrably impossible. Fifteen minutes allows the following minimum sustained image throughputs.

| Workload | Required throughput |
|---|---:|
| 2,048 images | 2.28 images/s |
| 4,096 images | 4.55 images/s |
| 45,056 images | 50.06 images/s |
| 413,696 images | 459.66 images/s |

The first two workloads look plausible with cached inputs. The complete conditional-estimation workload has not been budgeted.

### 2.1.5 Literature collision and lethal controls

[Leveraging Ecological Context in Biological Foundation Models at Scale](https://arxiv.org/abs/2612.03568) verifies adaptive ecological fusion with BioCLIP 2 using over 50 million multimodal observations. [Pl@ntDINO](https://arxiv.org/abs/2612.30777) further raises the competitive visual-recognition standard for plants.

The remaining contribution must concern constrained communication of alternative identities.

Mandatory competitors would include:

1. Optimized ecological graph partitioning.
2. Continuous margin-, entropy- and leading-class-conditioned partitioning.
3. A learned 256-message sender using the full calibrated confidence spectrum without subordinate identities.
4. An intact-versus-pooled comparison with independently optimized decoders.
5. Receiver-only ecological prediction and a visual estimate of geographic context.
6. A joint batch-coding baseline with the identical 2,080-bit allowance.

The proposed \(D(X)\) primarily measures improvement over top-class-only encoding. It does not isolate identity from confidence.

**Verdict:** Preserve the scientific question. Reject the proposed pilot, conditional knockout estimator and unsupported accuracy target.

---

## Blind-2 — Sparse Fourier measurements for panoramic registration

**Score: 21/40 — KILL**

### 2.2.1 Packet and displacement verification

| Quantity | Independent result |
|---|---:|
| Shared subset index | 10 bits |
| Phase payload | \(6\times5=30\) bits |
| Total per panorama | 40 bits |
| Batch packet | 2,592 bits = 324 B |
| Direct displacement ID | 9 bits |
| Independent-origin guessing probability | 0.1953125% |
| Angular bin width | \(0.703125^\circ\) |
| Catastrophic threshold | \(22.5^\circ\) |
| Five-bit phase step | \(11.25^\circ\) |
| Maximum nearest-bin phase error | \(5.625^\circ\) |

All packet arithmetic is correct.

For integer frequency measurements, uniqueness of the noiseless phase signature requires

\[
\gcd(512,k_1,\ldots,k_6)=1.
\]

Since \(512=2^9\), this reduces to requiring at least one odd frequency.

It prevents exact common periodicity in the unquantized signature. It provides no useful guarantee against small nonzero ambiguity margins or collisions after quantization.

### 2.2.2 What \(G\) and \(J\) actually measure

Expanding the cosine around zero,

\[
g_S(\delta)
=
\frac{\delta^2}{2}
\sum_j w_j\left(\frac{2\pi k_j}{512}\right)^2
+O(\delta^4).
\]

Thus \(J=g_S''(0)\) is correct.

Writing \(W=\sum_j w_j\),

\[
G(S)=W-
\max_{|\delta|_{\mathrm{circ}}\ge32}
\sum_j w_j\cos(2\pi k_j\delta/512).
\]

This is a real-valued sidelobe suppression objective.

The local-resolution versus global-ambiguity tradeoff is established in [multifrequency interferometry ranging](https://arxiv.org/abs/1202.1424) and [sparse-array optimization](https://www.mdpi.com/1424-8220/24/21/6810). Golomb rulers are related through difference-set design, although the proposed objective is not identical to the Golomb-ruler problem.

[CoSphere-SLAM](https://arxiv.org/abs/2611.22235) independently addresses panoramic Fourier alignment and symmetric false closures in a substantially richer registration system.

The remaining novelty is a particular measurement-selection policy under a 40-bit constraint.

### 2.2.3 Explicit counterexample to the corruption prediction

I exhaustively evaluated all relevant displacement bins with unit weights.

| Frequencies | GCD | \(J\) | \(G\) | Smallest nonzero separation |
|---|---:|---:|---:|---:|
| \(7,19,43,86,139,203\) | 1 | 10.5697 | 0.85357 | 0.85357 |
| \(245,247,249,251,253,255\) | 1 | 56.4849 | 0.02151 | 0.02151 |
| \(1,2,3,4,5,6\) | 1 | 0.0137 | 5.07612 | 0.00685 |
| \(1,32,64,96,128,160\) | 1 | 8.4818 | 0.07612 | 0.01921 |
| \(2,4,6,8,10,12\) | 2 | 0.0548 | 0 | 0 |

Let the first two rows be \(S_A,S_B\). They satisfy the proposed opposition,

\[
G_A>G_B,\qquad J_A<J_B.
\]

A phase-sign reversal of measurement \(i\) changes the separation to

\[
g_{S,i}^{\mathrm{flip}}(\delta)=
g_S(\delta)
-2w_i[1-\cos(2\pi k_i\delta/512)].
\]

The ordinary \(G\) objective does not optimize this expression.

For a noiseless common-feature phase model, I enumerated the 16 distinct sender-origin quantization residues and all six possible corrupted measurements using nearest-bin five-bit phases with half-up ties.

| Finite calculation | \(S_A\) | \(S_B\) |
|---|---:|---:|
| Clean exact residues | 16/16 | 15/16 |
| Catastrophic outcomes after corruption | 96/96 | 26/96 |
| Clean-correct to catastrophic transitions | **96/96** | **20/96** |
| Such transitions after enumerating the unknown flipped symbol in decoding | 0/96 | 0/96 |

The higher-\(G\) set is dramatically more vulnerable in this admissible construction.

This is an analytical counterexample, not a measurement of HELVIPAD performance. It demonstrates that the proposed inequality does not establish the claimed corruption robustness.

A suitable corruption-aware objective would explicitly incorporate the corrupted-symbol likelihood or worst-case corrupted separation. That extension moves the submission further into established robust measurement design.

### 2.2.4 Canonical coding and engineering traps

The canonical-landmark competitor fits exactly:

\[
2(9+11)=40\text{ bits}.
\]

An additional competitor can transmit a single 9-bit canonical orientation and devote the remaining 31 bits to reliability and alternative orientation evidence.

Other material problems include:

- A deterministic seam, tripod signature or rig asymmetry can reveal the original camera coordinate system.
- ResNet-50 downsampling does not automatically produce a shift-equivariant 512-column feature map.
- Upsampling a coarse representation cannot create independent high-frequency measurements.
- The subset index consumes 25% of the available information.
- A fixed subset can transmit eight five-bit phases.
- Full-profile correlation uses information unavailable in the constrained packet and must be identified as an oracle diagnostic.
- The receiver can marginalize over six possible sign reversals at negligible incremental computational expense.

The [HELVIPAD paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Zayene_HELVIPAD_A_Real-World_Dataset_for_Omnidirectional_Stereo_Depth_Estimation_CVPR_2025_paper.pdf) describes 29 recording sequences. The 39,553 pairs therefore provide far fewer independent scene units than the image count suggests. The [dataset documentation](https://huggingface.co/datasets/chcorbi/helvipad/blob/main/README.md) also contains conflicting license descriptions between its metadata and body.

**Verdict:** Retire the submission. The basic objective is classical, its corruption prediction admits a direct counterexample, and robust canonical coding remains an unresolved competitor.

---

## Blind-3 — Removing higher-order linguistic dependence by information projection

**Score: 27/40 — DEFER**

This is the strongest scientific proposal in the dossier.

### 2.3.1 Packet verification

| Quantity | Independent result |
|---|---:|
| Header | 8 B |
| Transcript | 100 B |
| Opus payload | 3,000 B |
| Total | 3,108 B |
| Duration | \(100(40\text{ ms})=4\text{ s}\) |
| Audio rate | 6,000 bit/s |
| Overall rate | 6,216 bit/s |
| Audio-only alternative | 6,200 bit/s |
| Hypotheses across 128 utterances | 65,536 |

The arithmetic is correct. Forty-millisecond Opus framing is supported by [RFC 6716](https://www.rfc-editor.org/rfc/rfc6716.html).

The protocol must specify raw packet framing, fixed-rate encoding, padding, codec delay and the treatment of utterances longer than four seconds.

### 2.3.2 Does the information projection exist?

Let the distinct positive-probability hypotheses be \(s_1,\ldots,s_n\). Define the slot-incidence matrix

\[
A_{(i,w),j}=\mathbf1\{s_{j,i}=w\}.
\]

The optimization is

\[
\min_{r\ge0}D_{\mathrm{KL}}(r\Vert p_0)
\quad\text{subject to}\quad Ar=Aq.
\]

If \(q\) is supported on the positive support of \(p_0\), feasibility follows immediately because \(r=q\) is feasible.

Strict convexity gives uniqueness. With a positive relative-interior solution, the Lagrange conditions give

\[
q_\perp(s)=
\frac{p_0(s)\exp[\sum_i h_i(s_i)]}{Z}.
\]

**The central projection formula is correct.**

Potential exceptions arise when:

- The copied transcript has zero CTC probability.
- A hypothesis cannot be represented by the specified acoustic tokenizer.
- Repeated CTC tokens require more frames than available.
- Numerical underflow creates artificial structural zeros.
- Multiple alignment paths are counted as separate transcripts.

These require explicit support management.

### 2.3.3 Sparse support can force exact collapse

For strictly positive \(q\), the feasible affine dimension is

\[
\dim\ker A=n-\operatorname{rank}(A).
\]

Whenever \(\operatorname{rank}(A)=n\),

\[
\boxed{q_\perp=q}
\]

for every compatible reference distribution.

I verified two 512-hypothesis constructions by exact rational elimination.

| Hypothesis support | Hypotheses | Rank | Remaining dimension |
|---|---:|---:|---:|
| Two-slot connected tree support | 512 | 512 | **0** |
| Complete \(16\times32\) slot combinations | 512 | 47 | **465** |

The first construction contains 256 pairs \((i,0)\) and 256 additional pairs \((0,j)\). Its slot marginals determine every individual hypothesis probability.

For two slots, this is the familiar absence of cycles in the bipartite support graph.

Real CTC beams can contain many alternatives with unique word-slot assignments. Such alternatives have their probabilities fixed by the marginal constraints. Recursive removal of fixed atoms can substantially reduce the effective interaction space.

Beam width alone gives no guarantee of a useful projection.

### 2.3.4 A nontrivial projection can still be beaten by ordinary decoding

I independently calculated IPF for a complete two-slot example.

Use

\[
p_0=
\begin{pmatrix}
0.24&0.36\\
0.16&0.24
\end{pmatrix},
\quad
q=
\begin{pmatrix}
0.35&0.26\\
0.01&0.38
\end{pmatrix}.
\]

IPF returns

\[
q_\perp=
\begin{pmatrix}
0.2196&0.3904\\
0.1404&0.2496
\end{pmatrix}.
\]

Maximum marginal discrepancy was zero at floating-point precision.

| Decoder | MAP output |
|---|---|
| Original fusion, \(\lambda=1\) | \((1,1)\) |
| Projected fusion | \((0,1)\) |
| Marginal word MAP | \((0,1)\) |
| Retuned fusion, \(\lambda=0.5\) | \((0,1)\) |
| Acoustic reference, \(\lambda=0\) | \((0,1)\) |

The projection generates a different answer. Every apparent recovery on this example can also be obtained by ordinary decoding.

I additionally verified a distribution with substantial changes in joint probability and identical joint MAP before and after projection.

The decisive distinction is between:

1. Existence of nonzero dependence.
2. A change in the projected distribution.
3. A change in sequence MAP.
4. A change toward the correct sequence.
5. A change that conventional tuning cannot recover.

The submission establishes the first two mathematically under suitable supports.

### 2.3.5 What exactly does the intervention preserve?

The exponential tilt preserves reference interaction contrasts on the existing support. For a complete two-slot rectangle,

\[
\frac{q_{\perp,11}q_{\perp,22}}
{q_{\perp,12}q_{\perp,21}}
=
\frac{p_{0,11}p_{0,22}}
{p_{0,12}p_{0,21}}.
\]

It can change joint entropy, correlations and mutual information. The claim that it preserves all original acoustic dependence is too broad.

Likewise, preserving aligned word marginals does not guarantee preservation of:

- Original acoustic frame posteriors.
- Subword-token probabilities.
- Unaligned word position probabilities.
- Sequence-level confidence.
- Token MAP under ties smaller than the numerical tolerance.

The reference \(p_0\) also includes the edit-distance copy prior and whatever linguistic dependence the acoustic model already learned.

### 2.3.6 Statistical headroom

The proposed necessary condition is correct:

\[
|\Delta A|\leq
P(\hat s_\perp\ne\hat s).
\]

With 128 independent speakers, a 3 pp observed improvement requires at least four net wins.

For an exact two-sided paired binomial test with no reverse losses:

| Wins | Losses | Exact \(p\) |
|---:|---:|---:|
| 4 | 0 | 0.12500 |
| 5 | 0 | 0.06250 |
| 6 | 0 | 0.03125 |

Even in the extremely favorable model where every disagreement is a projected-decoder win and the true improvement is precisely 3 pp, the probability of obtaining six or more wins among 128 speakers is only **18.77%**.

The pilot can reveal structural collapse. It cannot reliably establish the proposed effect.

### 2.3.7 Lethal literature and deployment checks

[Finding Consensus in Speech Recognition](https://arxiv.org/abs/cs/0010012) establishes confusion-network decoding and word-error minimization as longstanding alternatives. Marginal word MAP is optimal for fixed-slot Hamming loss, although utterance exact match and unrestricted edit-distance MBR have different objectives.

The recent [Do LLM Decoders Listen Fairly?](https://arxiv.org/abs/2604.21276v1) directly studies linguistic priors under acoustic degradation. Its existence leaves room for a specific marginal-preserving interaction study.

The [Common Voice 28 English release](https://mozilladatacollective.com/datasets/cmxnwz1m800fr07o0djeiyo91) is documented at 88.67 GB. Selecting 128 utterances does not automatically make acquisition lightweight.

Required preliminary evidence would include:

- Effective support rank and mass of fixed hypotheses.
- Joint MAP disagreement against a development-optimized fusion model.
- Disagreement against slot consensus and constrained MBR.
- Exact CTC rescoring for every unique hypothesis.
- Frozen alignment and tie-breaking procedures.
- A separate tuning split covering \(\lambda=0\), copy weight, acoustic temperature and length bias.

**Verdict:** DEFER. The intervention is mathematically legitimate and potentially interesting. Its observable decision space and incremental accuracy remain unsupported. The submitted 128-speaker screen cannot resolve the central baseline challenge.

---

## Blind-4 — Conversion-induced hallucination of nutrition values

**Score: 18/40 — KILL**

### 2.4.1 Direct prior-art confrontation

The December 2026 paper [Coherent but Wrong: Internal Incoherence and Transcript Reliance in Vision-Language Models](https://arxiv.org/abs/2612.29826v1) is a serious collision.

It demonstrates causal effects from modifying earlier model answers during conversation replay. It reports propagation to later related answers, stronger reliance under poor perception, and changes in answer probabilities even when decoded answers remain stable.

That overlaps with the central claim that a model uses earlier generated numerical text to resolve weak visual evidence.

The submission retains two narrower contributions:

- Genuine printed numerical disagreement with a physical conversion.
- Removal of attention to earlier generated digits while preserving visual access.

Those distinctions require unusually convincing natural examples and strong controls.

### 2.4.2 Packet and conversion verification

\[
8+4+6132=6144\text{ B}=49,152\text{ bits}.
\]

The image-only competitor has 6,136 payload bytes after the same eight-byte header.

[NIST's conversion reference](https://www.nist.gov/glossary-term/19621) supports the factor 4.184. For nonnegative integer \(J\), the conversion can be implemented exactly as

\[
g(J)=\left\lfloor\frac{125J+261}{523}\right\rfloor.
\]

The possibility of disagreement is real. Nutritional energy calculations can use separate component-wise kJ and kcal factors. For example, [Annex XIV of the food-information regulation](https://www.legislation.gov.uk/eur/2011/1169/annex/XIV/adopted/data.xht) lists protein and fat factors of 17/4 and 37/9 respectively.

| Illustrative composition | Calculated kJ | Calculated kcal | Rounded conversion |
|---|---:|---:|---:|
| 10 g protein | 170 | 40 | 41 |
| 10 g fat | 370 | 90 | 88 |
| 100 g protein | 1,700 | 400 | 406 |
| 100 g fat | 3,700 | 900 | 884 |

Thus discordance need not reflect printing errors.

### 2.4.3 Actual discordance prevalence remains unverified

The [Open Food Facts dataset card](https://huggingface.co/datasets/openfoodfacts/nutrient-detection-layout/blob/main/README.md) confirms:

- 2,884 training examples.
- 199 test examples.
- 3,083 total examples.
- Separate energy-value labels for kJ and kcal.
- Separate per-serving and per-100-g annotations.
- OCR-token-based supervision.

It does not provide the required audited prevalence

\[
P(g(J^*)\ne C^*)
\]

or the more restrictive prevalence

\[
P(\hat J=J^*,g(J^*)\ne C^*).
\]

A [published evaluation in the Open Food Facts project discussion](https://github.com/openfoodfacts/openfoodfacts-ai/discussions/387) identifies OCR errors inherited by the annotated reference, including merged energy tokens and misread numbers. It reports high extraction agreement under particular evaluation procedures, but uses different metrics and inputs.

**Neither the actual discordance rate nor the proposed 6,132-byte WebP exact-readability rate can be established from the available aggregate documentation.** Computing those would require the prohibited data inspection or experiment.

### 2.4.4 Saturation is a genuine threat

The available WebP payload produces the following image-rate allowances.

| Crop dimensions | Available bits/pixel |
|---|---:|
| \(256\times128\) | 1.4971 |
| \(256\times256\) | 0.7485 |
| \(512\times512\) | 0.1871 |
| \(1024\times1024\) | 0.0468 |

The crop policy and resolution determine the actual difficulty. The budget alone establishes no 50–80% accuracy regime.

There is an immediate logical ceiling on the prediction.

Let \(A_I\) denote intact-decoder accuracy conditional on \(\mathcal D\). Every incorrect conversion-attractor answer belongs to the error set. Therefore,

\[
\Delta P_{\mathrm{attractor}}\leq1-A_I.
\]

A 10 pp increase in conversion-attractor errors requires

\[
\boxed{A_I\leq90\%}
\]

on the specified discordant subset.

A five-point accuracy improvement requires \(A_I\leq95\%\).

Overall readability above 95% does not logically preclude a sufficiently difficult discordant subset. It does elevate the risk of a nearly empty mechanism test.

### 2.4.5 The screen has inadequate effective sample size

If 128 products are screened and 25% qualify, there are 32 mechanism examples.

At 32 examples:

- A 10 pp observed difference requires four net changes.
- A 5 pp difference requires two.
- Six wholly favorable paired changes are needed for the simple two-sided exact test at 5%.

Under an idealized 5% one-way effect, the probability of six or more favorable changes is:

| Qualifying independent products | Probability |
|---:|---:|
| 32 | 0.46% |
| 64 | 10.01% |
| 96 | 34.80% |
| 128 | 62.16% |

Product-family clustering and opposing changes further weaken the test.

### 2.4.6 The knockout and competitors

A complete causal mask must ensure that:

- The first kcal prediction is computed from a masked separator position.
- No later key/value cache contains unmasked information from the kJ digits.
- Separator states are recomputed under the mask.
- Numeric tokenization, width and stopping rules are identical.
- Both arms retain the same original visual and sender-OCR information.

The reflective foil

\[
C_{\mathrm{foil}}=2C^*-g(J^*)
\]

preserves numerical distance. It can substantially change character-edit distance, digit frequency, numerical plausibility and token count. It can also leave the valid answer range.

The strongest conventional competitor remains

\[
\hat C_\eta=\arg\max_C
\left[\ell_{\mathrm{OCR}}(C)-\eta|C-g(\hat J)|\right].
\]

It must include \(\eta=0\), confidence-dependent weighting and joint uncertainty over kJ candidates. There is already public [nutrition OCR software](https://github.com/karemdm/nutrilabel-ocr) incorporating approximate energy-conversion consistency checks.

The four-byte sender estimate presents an additional difficulty. If OCR on the original panel already gives excellent kcal identification, transmitting and copying those bytes answers the task directly.

**Verdict:** KILL. The broad causal observation has already been established by closely related contemporary work. The new natural experiment has no demonstrated eligible sample size, residual difficulty or advantage over existing deterministic extraction.

---

## Blind-5 — Compressed seismic cross-spectral phase

**Score: 21/40 — KILL**

### 2.5.1 Independent packet verification

| Field | Bits |
|---|---:|
| S–P interval | 12 |
| Arrival confidence | 20 |
| \(30\times2\times4\) phase symbols | 240 |
| Corresponding reliability symbols | 240 |
| **Source** | **512** |
| Eight 8-byte source packets | 512 |
| Ten 8-byte coded packets | **640** |

The RS construction can be implemented as eight parallel RS(10,8) byte-symbol codewords.

It recovers any two erased packets. Two separate bursts containing more than two erased packets are not generally correctable.

The differential answer has

\[
2(4095)+1=8191
\]

possible values, requiring 13 bits. The local 12-bit interval spans 0–40.95 seconds.

All these calculations are correct.

### 2.5.2 Cross-spectral slope derivation

Define residual arrival offsets relative to the estimated window centers,

\[
e_{s,X}=s_X-\hat s_X,\qquad
e_{p,X}=p_X-\hat p_X.
\]

Under an ideal shifted-template model,

\[
C_X(f)\approx
A_X(f)e^{-i2\pi f(e_{s,X}-e_{p,X})}.
\]

Then

\[
C_X(f)C_Y^*(f)\approx
A_X(f)A_Y^*(f)
e^{-i2\pi f(D-\hat D_0)},
\]

where

\[
\hat D_0=(\hat s_X-\hat p_X)-(\hat s_Y-\hat p_Y).
\]

The signed residual is identifiable through the slope if the nuisance cross-phase \(A_XA_Y^*\) is sufficiently stable.

I checked a two-second-window construction with frequencies 0.5–15 Hz in 0.5 Hz increments and a true residual of 190 ms.

| Calculation | Recovered lag | Peak normalized score |
|---|---:|---:|
| Ideal phase | 190 ms | 1.000000 |
| Four-bit sender phase | 190 ms | 0.993146 |

This verifies that quantization alone need not destroy the timing signal.

### 2.5.3 Quantization and identifiability

| Quantity | Independent result |
|---|---:|
| Four-bit phase step | \(22.5^\circ\) |
| Maximum nearest-bin error | \(11.25^\circ\) |
| RMS uniform quantization error | 0.11336 rad |
| Ideal expected phasor attenuation | 0.993587 |
| Lag hypotheses at 10 ms resolution | 101 |
| Idealized slope standard error | 0.538 ms |

The final number assumes two independent components, correct unwrapping, a common phase model and independent quantization noise. The shared vertical P spectrum means component independence is especially questionable.

Frequency choice matters. For two-second DFT indices \(n_j\),

\[
T_{\mathrm{alias}}=\frac{2}{\gcd(n_1,\ldots,n_{30})}.
\]

Examples:

| Frequency index selection | Alias period |
|---|---:|
| 1 through 30 | 2 seconds |
| Even indices through 60 | 1 second |
| Multiples of three through 90 | 0.667 seconds |

Even-index selection makes the two endpoints of the proposed \(\pm500\) ms search indistinguishable. The frequency set is unfrozen.

### 2.5.4 The physical assumption is substantially stronger than same-station pairing

Cross-event cancellation requires sufficiently consistent source, propagation, radiation and component-response relationships.

Same station and acquisition order do not guarantee:

- Similar hypocentral paths.
- Similar focal mechanisms.
- Compatible S-wave polarization.
- Consistent relative P/S polarity.
- Absence of multipath interference.
- Similar window truncation.

Classical differential timing already uses like-phase cross-correlation between sufficiently similar earthquakes, as illustrated by [microearthquake differential-time measurements](https://seismica.library.mcgill.ca/article/view/1354/1606).

The dossier's [arXiv:2611.35564](https://arxiv.org/abs/2611.35564) is a theoretical investigation of source elimination and covariance geometry. Its seismic illustration is explicitly hypothetical. It does not establish a practical advantage for this proposed phase code.

### 2.5.5 Stronger 512-bit baselines fit immediately

The following alternatives match the original source budget exactly.

| Alternative | Construction | Total |
|---|---|---:|
| Timing distributions | 12-bit interval + 20 confidence bits + two 60-bin four-bit posterior arrays | 512 |
| Sparse timing mixtures | 12 + 20 + two sets of twelve 20-bit mixture records | 512 |
| Envelope correlation | 12 + 20 + two 60-sample four-bit normalized envelopes | 512 |

The posterior encoding can directly represent multiple plausible arrival times.

The proper decision for the submitted tolerance metric maximizes covered posterior mass,

\[
\hat D=
\arg\max_d\sum_{u:\,|u-d|\le100\mathrm{ms}}
p(D=u\mid\text{received information}).
\]

Simple subtraction of independently selected maximum-probability picks is a weaker competitor.

The private reference prevents transmission of the final differential answer. It does not prevent transmission of a sufficient local timing statistic.

### 2.5.6 The even-symmetrization knockout is insufficient

For a normalized symmetric lag grid,

\[
L_{\mathrm{even}}(\tau)
=\frac{L(\tau)+L(-\tau)}2
\]

does preserve absolute-lag probabilities.

For example:

| Distribution | Negative | Zero | Positive |
|---|---:|---:|---:|
| Original | 0.05 | 0.15 | 0.80 |
| Symmetrized | 0.425 | 0.15 | 0.425 |

But it changes the maximum probability from 0.80 to 0.425 and forces the signed mean to zero.

Any useful signed correction will suffer under this knockout, including corrections arising from:

- Systematic picker bias.
- Asymmetric window placement.
- Station-specific calibration.
- Envelope asymmetry.
- Differences in local confidence.
- Learned timing priors.

Retaining the original peak confidence as an auxiliary scalar does not reconstruct the original decision geometry.

Consequently, a positive intact-versus-even result establishes that signed correction information matters. It cannot identify the physical origin of that information.

### 2.5.7 Dataset feasibility

The [CRLBD v1.0.1 record](https://zenodo.org/records/21620238) verifies 224,573 event records, 13,918 earthquakes and 127,629 manual S picks.

Only

\[
127629/224573=56.83\%
\]

of the event records have manual S picks.

Under a merely illustrative independence assumption, approximately 32.30% of arbitrary record pairs would have both S picks. Same-station and event-disjoint pairing change this proportion.

The event archive is approximately 12 GB compressed. The release contains multiple instrument types and substantial swarm structure. A 512-pair cached screen would be computationally plausible, but the required waveform similarity and baseline error rates have not been established.

**Verdict:** KILL. The phase calculation is sound under an idealized physical model. The submitted pairing protocol fails to guarantee that model, and the knockout cannot separate the claimed mechanism from ordinary signed timing calibration.

---

## Blind-6 — Dispersion-conditioned semantic refinement

**Score: 22/40 — KILL**

This submission contains the strongest analytical calculation and the clearest analytical failure of causal attribution.

### 2.6.1 Exact Markov channel reproduction

The dispersion support contains

\[
12+20=32
\]

values.

Its stationary distribution is uniform because the transition kernel is

\[
P=0.95I+0.05\frac{\mathbf1\mathbf1^\top}{32}.
\]

The delivery-count support is

\[
\{6,\ldots,25\}
\cup\{52,\ldots,63\}
\cup\{65,\ldots,76\}
\cup\{103,\ldots,122\}.
\]

There are 64 equiprobable stationary delivery counts.

Conditional on previous dispersion \(d\),

\[
P(K=k\mid d)
=
0.475\mathbf1\{|k-64|=d\}
+\frac{0.05}{64}
\]

for every supported \(k\).

My enumeration returned:

| Quantity | Result |
|---|---:|
| Conditional probability of either favored count | 0.47578125 |
| Probability of each other count | 0.00078125 |
| Conditional mean for every history | 64 |
| Per-position success probability | 0.5 |
| Stationary variance of \(K\) | 1,511.25 |
| Conditional variance at \(d=1\) | 76.5125 |
| Conditional variance at \(d=58\) | 3,271.3625 |

The TV calculation is exactly correct:

\[
\operatorname{TV}
=0.95\left(1-\frac1{32}\right)
=\boxed{0.9203125}.
\]

TV provides a loose information-relaxed bound for bounded decision utility. It is not an estimate of task improvement.

### 2.6.2 Wire budget

| Resource | Amount |
|---|---:|
| Forward bytes per block | \(128(32)=4096\) |
| Source bytes | 1,664 |
| Parity bytes | 2,432 |
| Two forward blocks | 65,536 bits |
| Reverse and forward control | 10 bits |
| **Total** | **65,546 bits** |

Five bits encode 32 dispersion states and five bits encode 32 profiles.

The arithmetic assumes the initialization profile is public and the two control messages are delivered reliably. Their physical protection and framing require specification.

### 2.6.3 Independent optimization

I reproduced the full threshold-allocation problem using a deterministic integer dynamic program.

Define

\[
h(b)=0.06+0.82(1-e^{-7b/4096}),
\qquad
T_d(k)=P(K\ge k\mid d).
\]

Sort layer thresholds in nondecreasing order. Adding a layer of width \(k\) after \(s\) source bytes changes expected utility by

\[
T_d(k)[h(s+k)-h(s)].
\]

The dynamic program enumerates allowed thresholds \(1,\ldots,128\), number of allocated layers and total source bytes, ending at exactly 32 layers and 1,664 source bytes.

I also independently solved the continuous allocation using the concavity of \(h\), the resource multiplier and pooling adjacent cumulative byte levels whenever the unconstrained solution violated monotonicity.

#### Reproduction table

| Competitor | Dossier | Independent calculation |
|---|---:|---:|
| Fixed progressive, relaxed | 59.59% | **59.591713%** |
| Relaxed fixed plus one successful packet | 60.01% | **60.009296%** |
| Best adaptive single threshold, relaxed rate | 64.64% | **64.639493%** |
| Adaptive progressive, exact integer optimum | 68.19% | **68.188668%** |
| Independently shuffled optimum profiles | 49.51% | 49.559005% |
| Fixed continuous, exact source equality | — | 59.301238% |
| Fixed integer, exact source equality | — | 59.282749% |
| Equal \(k_j=52\) | — | 59.093582% |

The supplied headline numbers are reproducible.

There is a significant qualification concerning the continuous relaxation.

### 2.6.4 The reported fixed relaxation also relaxes source equality

The 59.591713% optimum uses the following fractional layer counts.

| RS threshold | Fractional layer count |
|---:|---:|
| 14 | 2.372307 |
| 15 | 3.868331 |
| 52 | 25.759362 |

The implied source size is **1,430.724 bytes**, below the imposed 1,664-byte equality.

Likewise the additional-packet relaxation uses **1,414.680 bytes**.

This is a valid favorable upper bound for the fixed competitor when the source constraint is relaxed appropriately. The interpretation must explicitly acknowledge both relaxations.

Under the exact source equality, the fixed continuous optimum instead has thresholds

\[
(15,52,103)
\]

with fractional multiplicities

\[
(2.985666,26.848263,2.166071).
\]

An exact feasible integer fixed optimum is

\[
\{15^1,16^2,52^{25},54^1,57^1,103^2\}.
\]

Here superscripts indicate multiplicity.

### 2.6.5 Reproducing the shuffled result

The dossier does not supply its actual 32 integer profile vectors or shuffle convention.

My independently optimized bank gives 49.559005% when the chosen profile index is independent of the channel history. A uniform shuffle explicitly excluding the true index gives 48.958048%.

I additionally verified that the reported rounded numbers are mutually compatible. In the optimal bank, replace just the \(d=50\) profile

\[
\{14^{19},103^7,107^1,114^5\}
\]

with the feasible near-optimal profile

\[
\{14^{19},107^6,108^7\}.
\]

Both have 32 layers and 1,664 source bytes.

The reconstructed witness gives:

| Quantity | Independent witness |
|---|---:|
| Correctly conditioned | **68.186105%** |
| Independently shuffled | **49.507746%** |
| Advantage over reported fixed relaxation | **8.594392 pp** |
| Advantage over adaptive single rate | **3.546612 pp** |

These round to all four submitted values.

This is a compatibility witness constructed during the audit. It does not identify the original unpublished allocation.

### 2.6.6 Fatal mechanism failure — Arm B captures the analytical gain

The submitted proxy depends only on

\[
b(K)=\sum_j k_j\mathbf1\{K\ge k_j\}.
\]

It contains no variable describing:

- Region aggregation.
- Semantic dependency structure.
- Boundary preservation.
- Representation geometry.
- Feature covariance.
- Task-specific refinement order.

Consider one universal ordered semantic bitstream containing 1,664 source bytes. For each dispersion state, split this same stream into the optimized layer widths, ordered from lowest to highest threshold.

Whenever \(K\) packets arrive, the completely recovered layers constitute a prefix whose length is \(b(K)\).

The resulting utility is exactly the dossier's \(h(b(K))\).

Therefore, within the submitted analytical model,

\[
\boxed{
U_D(K,d)=U_B(K,d)
}
\]

for every delivery count and history when both arms use the same protection schedule.

Consequently,

\[
\boxed{\mathbb E[U_D-U_B]=0}.
\]

All 8.59 pp can be obtained by ordinary protection adaptation within this model.

The semantic-representation intervention has zero demonstrated analytical headroom.

This is especially consequential given [Matryoshka Semantic Learning](https://arxiv.org/abs/2612.29112v1), which explicitly proposes a universal nested embedding with useful prefixes and reports robustness to substantial segment losses. [ReLViC](https://arxiv.org/abs/2608.30202v1) independently develops dispersed packetization and controllable dependencies under packet loss.

### 2.6.7 A further systematic-recovery challenge

The proxy discards incomplete systematic layers entirely.

Take the simple fixed \(k_j=52\) design. Shift the systematic positions of successive columns by four packet positions around the 128-position block.

I verified that every physical packet then contains exactly 13 systematic source bytes.

For independently useful source bytes, the recovered-byte count becomes

\[
b_{\mathrm{partial}}(K)=
\begin{cases}
13K,& K<52,\\
1664,& K\ge52.
\end{cases}
\]

Using the same hypothetical response curve gives:

| Fixed representation calculation | Expected proxy utility |
|---|---:|
| Equal threshold, complete layers only | 59.0936% |
| Equal threshold with useful systematic bytes | **66.4094%** |
| Ideal recovered-byte ceiling \(b=\min(32K,1664)\) | 73.1864% |

The partial-recovery example assumes the individual received source bytes can contribute independently. Real semantics may violate that assumption.

It nevertheless demonstrates how a very simple admissible competitor can reduce the reported adaptive advantage to approximately **1.78 pp** even before applying adaptive protection to that competitor.

Packet exchangeability leaves whole-codeword count recovery invariant. It does not eliminate the significance of the semantic placement of systematically received descriptions.

### 2.6.8 Dataset and accounting issues

The [FLAIR-HUB documentation](https://huggingface.co/datasets/IGNF/FLAIR-HUB/blob/main/README.md) confirms 241,100 patches, 16 held-out domains and the 15 evaluated land-cover classes.

The [specified pretrained model](https://huggingface.co/IGNF/FLAIR-HUB_LC-A_IR_swinbase-upernet) requires near-infrared, red and green inputs. It reports 64.13% mIoU and 77.45% overall accuracy.

I independently averaged the published class recalls, obtaining **76.8947% macro recall**. That matches the proposed primary metric much more closely than mIoU.

Additional concerns:

- The full compressed multimodal release is documented at 726 GB, although selected aerial files can be acquired separately.
- The 1,664 source bytes allow just 0.05078 bits per pixel on \(512\times512\) patches.
- The 32-profile representation-learning workload lacks an explicit compute budget.
- If both initialization and adaptive blocks contribute equally to evaluation, adaptation benefits only the second block. The exact integer gain over fixed falls to approximately 4.45 pp per evaluated block.
- Content-dependent profile selection must not introduce an uncharged five-bit semantic side channel.

**Verdict:** KILL. The channel construction and numerical analysis are strong. The analytical model supports the competing explanation completely. No positive representation-by-dispersion interaction has been established.

---

## Blind-7 — ACK-conditioned pose observability

**Score: 24/40 — DEFER**

### 2.7.1 Packet verification

| Quantity | Independent result |
|---|---:|
| Coordinates | 48 bits |
| Product-quantized descriptor | 64 bits |
| Confidence and uncertainty | 16 bits |
| Landmark record | 128 bits = 16 B |
| Source landmarks per round | 48 |
| Maximum source landmarks | 96 |
| Forward wire cost | 16,384 bits |
| Feedback | 8 bits |
| **Total** | **16,392 bits** |

The six 12-bit pose coordinates consume 72 bits. This is a conventional representation, not an information-theoretic minimum. Its actual precision depends on the translation range and rotation parameterization.

### 2.7.2 Exact Gilbert–Elliott reproduction

Using state order \(B,G\),

\[
T=
\begin{pmatrix}
0.60&0.40\\
0.15&0.85
\end{pmatrix}.
\]

The stationary distribution is

\[
\pi_B=\frac3{11},\qquad
\pi_G=\frac8{11}.
\]

For every eight-packet mask \(m\),

\[
P(m)=\pi_{m_1}
\prod_{i=2}^{8}T_{m_{i-1},m_i}.
\]

I enumerated all 256 masks using exact rational arithmetic.

For systematic positions 1–6 followed by parity positions 7–8, the number of usable source packets is

\[
R(m)=
\begin{cases}
6,&\sum_i m_i\ge6,\\
\sum_{i=1}^6m_i,&\sum_i m_i<6.
\end{cases}
\]

| Usable source packets | Usable landmarks | Exact probability |
|---:|---:|---:|
| 0 | 0 | 2.120727% |
| 1 | 8 | 4.241455% |
| 2 | 16 | 8.041091% |
| 3 | 24 | 12.994364% |
| 4 | 32 | 7.521863% |
| 5 | 40 | 3.527311% |
| 6 | 48 | 61.553190% |

The partial usable probability is exactly

\[
P(1\le R\le5)
=
\frac{79917381}{220000000}
=
\boxed{0.363260822727}.
\]

The submitted value is correct.

The required conditional improvement is

\[
\frac{0.03}{0.363260822727}
=
\boxed{8.25853\text{ pp}}.
\]

### 2.7.3 The second round makes the requirement stricter

Assuming the channel continues directly into the next round without an intervening transition for feedback, exact enumeration gives:

| Second-round quantity | Previous state B | Previous state G |
|---|---:|---:|
| Expected successful packets | 5.224141 | 6.040947 |
| Zero usable source packets | 4.6656% | 1.1664% |
| Partial recovery | 45.8826% | 32.7424% |
| Complete recovery | 49.4518% | 66.0912% |

The joint probability of partial first-round recovery and some usable second-round information is

\[
P(E)=0.3530999656944.
\]

Therefore an intervention operating exclusively through second-round landmark selection requires

\[
\boxed{\Delta_E\ge8.49618\text{ pp}}.
\]

An immediate necessary baseline ceiling follows.

If the strongest geometrically balanced adaptive competitor already succeeds on more than

\[
1-\frac{0.03}{0.3530999656944}
=
\boxed{91.5038\%}
\]

of these actionable cases, a three-point unconditional gain is impossible.

No estimate of that conditional baseline accuracy is supplied.

### 2.7.4 Packet placement affects the calculation

I enumerated all \(\binom86=28\) choices of systematic positions.

| Layout | Partial usable probability |
|---|---:|
| Original contiguous systematic layout | 36.326082% |
| Some cyclically shifted layouts | 37.248599% |
| Maximum over all 28 layouts | 37.407653% |

The original 8.26 pp requirement applies to a particular placement.

The full HMM baseline also simplifies materially. Since reception reveals the channel state exactly, the final first-round mask bit is sufficient for the future channel distribution, assuming known stationary transitions and the specified timing. Earlier ACK bits matter through surviving landmark identity.

A strong competitor can exploit the complete future-mask likelihood without learning a hidden-state estimator.

### 2.7.5 Exact balanced-packet counterexample

Define the information contribution of systematic packet \(j\) by

\[
Q_j=\sum_{i\in j}
p_iJ_i^\top\Sigma_i^{-1}J_i.
\]

Suppose geometrically balanced construction achieves

\[
Q_1=Q_2=\cdots=Q_6=Q.
\]

Then for every partial ACK mask with \(r\) surviving source packets,

\[
F_A=\lambda I+rQ.
\]

Any matched alternative \(A'\) with equal delivered count satisfies

\[
F_{A'}=F_A.
\]

The eigenspace intervention therefore gives

\[
\widetilde F_A=F_A
\]

up to numerical choices within degenerate eigenspaces, which leave the matrix unchanged.

Under this admissible construction,

\[
\boxed{\Delta_{\mathrm{rotation}}=0}.
\]

A full HMM and a greedy information-based selector can retain all useful channel adaptation even when this intervention has no effect.

This establishes that the channel statistics alone supply no lower bound on directional headroom.

### 2.7.6 Quantitative approximate-balance bound

There is also a useful conservative test for nearly balanced packets.

Suppose the actual and substituted planning matrices satisfy

\[
c^{-1}F_A\preceq\widetilde F_A\preceq cF_A.
\]

Adding the same positive-semidefinite second-round information preserves these inequalities.

For six-dimensional centered Gaussian predictions, KL divergence and Pinsker's inequality give the following bound on the change in success probability for any fixed action:

\[
|\Delta P|
\leq\frac12\sqrt{6(c-1-\log c)}.
\]

Comparing the optimum under the two planning matrices costs at most twice this bound.

At \(c=1.04\), the maximum conditional planning regret is **6.8379 pp**. Multiplication by the actionable probability gives

\[
0.3530999657(0.0683792)
=
\boxed{2.4145\text{ pp}}.
\]

The corresponding sufficient critical factor is approximately \(c=1.04986\).

This provides an inexpensive analytical rejection criterion. If the substituted and actual matrices stay within that factor across all actionable cases, the proposed Gaussian planning model cannot support three points of overall improvement.

This is a bound on the stated planning model. Actual PnP failures can depart from the Gaussian approximation, and the dossier supplies no measured matrix ratios.

### 2.7.7 The knockout does not establish superiority over greedy log-det

For a candidate rank-one measurement \(vv^\top\), the log-determinant gain is

\[
\log\det(F+vv^\top)-\log\det F
=
\log(1+v^\top F^{-1}v).
\]

Thus greedy log-det already targets poorly constrained directions.

For example, along information eigenvalues 1 and 9, equal-strength measurements yield improvements

\[
\log2=0.693147,\qquad
\log(10/9)=0.105361.
\]

A standard greedy selector strongly prefers the weak direction.

The proposed eigenspace manipulation can therefore hurt an established comparator as well. Observing a knockout effect would demonstrate directional sensitivity while leaving open whether the new optimization improves on conventional selection.

The literature collision is substantial. The 2015 paper is [Zhang and Vela, Good Features to Track for Visual SLAM](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Zhang_Good_Features_to_2015_CVPR_paper.html). The dossier misattributes the second author. Later [Good Feature Selection for Least Squares Pose Optimization in VO/VSLAM](https://arxiv.org/abs/1905.07807) explicitly develops Max-logDet selection.

### 2.7.8 Dataset and engineering risks

The [Monado SLAM paper](https://arxiv.org/html/2508.00088v1) verifies 64 sequences and five hours fifteen minutes of non-calibration recordings across three headsets in one indoor environment.

Consequences include:

- A training-only shared map could make compact pose communication highly competitive.
- Motion priors may memorize recurring trajectories and room structure.
- Stereo overlap is limited for some headsets.
- Camera extrinsics, timestamp alignment and Lighthouse reference transforms must be frozen.
- The Fisher-information approximation ignores matching ambiguity, outlier rejection and RANSAC breakdown.
- Translation and rotation coordinates need a fixed dimensional normalization before eigenspace substitution.
- Nearly repeated eigenvalues produce unstable eigenvectors.
- Candidate batch construction must exclude inaccessible private-reference information.

The computational claim also needs tightening. Exhaustively combining 200 image pairs with all 256 initial masks and all 256 future masks already produces **13,107,200 mask-pair cases**, before considering candidate batches or numerical Gaussian integration.

Caching and factorization may make planning feasible. Exhaustive PnP evaluation across the same combinations has no credible supplied budget.

**Verdict:** DEFER. The channel accounting is correct and the scientific question is plausible. The required directional advantage after balancing and greedy log-det selection has no demonstrated support.

---

# 3. Binding Section-3 disposition

## `ZERO_ADVANCE`

No candidate reaches 28/40.

No candidate receives authorization to enter a Section-3 experimental protocol. Accordingly, there is no candidate-specific G01–G08 preregistration to commit.

**Authorized experimental expenditure for this round: zero.**

| Resource | Authorized |
|---|---:|
| Dataset downloads | 0 |
| GPU inference | 0 A800 GPU-min |
| Empirical CPU experiments | 0 |
| Training or fine-tuning | 0 |
| Candidate advancements | 0 |

## 3.1 Structural lessons for subsequent submissions

### G01 — Establish a meaningful information constraint

A private receiver observation prevents transmission of certain final answers. It frequently leaves a cheap sufficient local statistic available.

Examples include the local S–P interval, canonical panoramic orientation, printed kcal estimate and shared-map camera pose.

Every proposal must demonstrate why that statistic is insufficient.

### G02 — Freeze the exact wire contract

Include headers, packet identifiers, code selection, control reliability, side information, cropping rules and shared codebook assumptions.

Any adaptive choice observable to the receiver can convey information.

### G03 — Verify intervention feasibility analytically

Before proposing a knockout, establish that it can actually change the decision.

Three examples from this review:

- Blind-3 requires nonzero effective support dimension and meaningful MAP disagreement.
- Blind-6 requires a utility model sensitive to representation structure.
- Blind-7 requires materially different information matrices after balanced packetization.

### G04 — Measure incremental headroom against the strongest competitor

The relevant quantity is

\[
\Delta_{\mathrm{residual}}
=
A_{\mathrm{proposed}}
-
\max_{b\in\mathcal B_{\mathrm{admissible}}} A_b.
\]

The baseline family must include ordinary calibration, direct statistics, robust decoding, adaptive protection and classical optimization wherever applicable.

### G05 — Separate mechanism evidence from engineering performance

A successful knockout and a successful practical competitor comparison are distinct requirements.

Removing signed timing information, rotating pose uncertainty or masking generated context can damage performance even when a much simpler method already achieves the same accuracy.

### G06 — Establish statistical attainability

An overall desired effect \(\delta\) restricted to an actionable stratum of probability \(p\) requires

\[
\Delta_{\mathrm{conditional}}\geq\frac{\delta}{p}.
\]

For paired binary outcomes,

\[
|\Delta A|\leq P(\text{different decisions}).
\]

If the strongest baseline's actionable-stratum error probability is below \(\delta/p\), the desired effect is impossible.

Sampling plans must use independent speakers, observers, recording sequences, product families, earthquake events or geographic domains as appropriate.

### G07 — Account for the complete compute path

Include frozen-model extraction, baseline tuning, support construction, repeated intervention evaluation, codec search, inference, statistical aggregation and any required calibration.

A small cached evaluation does not establish the affordability of producing that cache.

### G08 — Reject unsupported numerical targets

A stated desirable baseline range is a hypothesis about an unknown empirical distribution.

It cannot substitute for demonstrated uncertainty, eligible-example prevalence or residual error mass.

## 3.2 Final disposition

| Candidate | Condition that would justify reconsideration |
|---|---|
| Blind-1 | A feasible conditional-identity estimator and demonstrated residual value beyond optimized ecological partitioning. |
| Blind-2 | A genuinely new corruption-aware objective surviving canonical coding and robust phase decoding. |
| Blind-3 | Substantial effective beam freedom and sequence-level disagreement beyond optimized fusion and consensus decoding. |
| Blind-4 | A sufficiently large independently verified discordant population and an intervention demonstrating a conversion-specific causal effect beyond the December prior art. |
| Blind-5 | A physically justified pairing contract and signed information advantage beyond matched-rate posterior and envelope transmission. |
| Blind-6 | Positive representation-dependent headroom after granting the universal codec identical adaptive RS protection and systematic recovery. |
| Blind-7 | Evidence of at least 8.50 pp actionable headroom after geometry balancing, exact channel forecasting and competitive directional selection. |

---

**Final ruling: `ZERO_ADVANCE`.**

Blind-3 merits the most serious reconsideration. Blind-6 supplies the clearest warning for subsequent rounds. Its numerical calculations are reproducible, its channel is well constructed, and its reported improvement can be achieved entirely by its own competing explanation.