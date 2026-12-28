# Round 11 — Panel A | Three counterintuitive Layer-1 anomalies

## Source-first benchmark selection

If I had zero local files, I would start with these three public datasets. Each provides ground truth independently of the codec being evaluated.

| Proposal | Public dataset | Independent statistical unit | Primary verifiable outcome |
|---|---|---|---|
| A1 — More bits destroy ranking information | [FigureQA](https://www.microsoft.com/en-us/research/project/figureqa-dataset/) | Original chart | Brier score for the true maximum bar |
| A2 — Better generative distribution matching increases factual errors | [CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/) | Original scene | Absolute and squared object-count error |
| A3 — Less bursty packet loss damages note identity | [NSynth](https://magenta.tensorflow.org/datasets/nsynth) | Instrument, with notes nested within it | Graded pitch-identification loss |

FigureQA provides underlying numerical data and bounding boxes, CLEVR provides scene graphs and executable question programs, and NSynth provides MIDI pitch annotations with instrument-disjoint splits. [FigureQA dataset paper](https://arxiv.org/abs/1710.07300) · [CLEVR documentation](https://cs.stanford.edu/people/jcjohns/clevr/) · [NSynth documentation](https://magenta.tensorflow.org/datasets/nsynth)

## Executive results

**All three finite counterexamples were verified using pure Python in memory**, including exact rational arithmetic for the principal optimization results. No temporary files were created.

| | Improved conventional objective | Worsened semantic objective | Strongest classical check |
|---|---|---|---|
| **A1** | Latent distortion falls 73.8% | Winner Brier rises from 0 to 0.25 | Global optimization over every vector partition |
| **A2** | Count-distribution TV falls from 0.25 to 0 | Count MAE rises 50% | Exhaustive optimization over all four-output scalar codes |
| **A3** | Pitch MSE falls 53.0% | Graded identification loss rises 26.0% | Information bound over arbitrary three-bit packet encoders |

These are mathematical witnesses and falsifiable research proposals. The neural-codec experiments on the public datasets remain to be performed.

### Important scope of the immunity claims

An unrestricted semantic encoder can always spend its additional bits reproducing an existing lower-rate solution. Likewise, an optimal receiver can ignore additional observations.

Consequently, a universal claim that additional information necessarily increases optimal semantic risk would be false.

The separations below establish something more useful for codec research. They identify conditions under which **improving a specified compression objective forces semantic deterioration**, even after granting classical competitors optimal decoding, calibration and source-code redesign within the stated resource and objective constraints.

---

# A1. The extra codeword that annihilates a visual relation

## 1. Title & overturned intuition

**Globally optimal higher-rate vector quantization can destroy information that every lower-rate optimum preserves.**

A larger VQGAN vocabulary can improve reconstruction substantially while merging visually distinct relational facts into one token. The failure arises from the geometry of the optimal partition itself.

The relevant architecture is the visual codebook underlying [VQGAN](https://arxiv.org/abs/2012.09841).

## 2. Quantitative phenomenon & Python-verified prediction

Consider a chart containing four bars. Its maximum-bar identity is \(Y\in\{0,1,2,3\}\).

Construct twelve equiprobable five-dimensional latent vectors

\[
X=(a e_Y,b),
\]

where \(e_Y\) is a four-dimensional one-hot vector and

\[
(a,b)\in\{(2,0),(6,3),(6,-3)\}.
\]

The first four coordinates represent relative bar heights. The fifth represents a visual nuisance such as chart styling.

Train a globally optimal \(K\)-entry Euclidean codebook with distortion

\[
D_K=\min_Q \mathbb E\|X-\mathbb E[X\mid Q(X)]\|^2.
\]

Give the receiver the exact semantic posterior. Its best achievable multiclass Brier score is

\[
R_K=\mathbb E\left[
1-\sum_y P(Y=y\mid Q(X))^2
\right].
\]

### Exact results

| Codebook size | Fixed-length bits | Optimal distortion | Optimal posterior Brier |
|---:|---:|---:|---:|
| 4 | 2 | \(86/9=9.5556\) | **0** |
| 5 | 3 | 7 | 0.25 |
| 6 | 3 | 5.5 | 0.25 |
| 7 | 3 | 4 | 0.25 |
| 8 | 3 | \(5/2=2.5\) | **0.25** |
| 9 | 4 | 1 | 0.25 |
| 12 | 4 | 0 | 0 |

At four entries, the unique optimal partition groups vectors by winner.

At eight entries, all four globally optimal partitions merge the four low-contrast vectors into one centroid. The receiver loses the winner completely on one-third of the population.

Thus

\[
R_8=\frac13\left(1-\frac14\right)=\frac14.
\]

Bayes classification accuracy falls from 100% to 75%.

The deterioration persists across several consecutive codebook sizes.

### Stronger separation against classical redesign

I exhaustively optimized the joint distortion–Brier frontier using subset dynamic programming. Every eight-symbol encoder satisfies

\[
\boxed{D+\frac{20}{3}R\geq\frac{25}{6}}.
\]

Consequently,

- At \(D=2.5\), semantic Brier must be at least 0.25.
- Even allowing 10% extra distortion, \(D\leq2.75\), Brier must remain at least **0.2125**.
- Perfect winner recovery requires \(D\geq25/6=4.1667\).

This last result directly quantifies the cost of fixing the anomaly.

### Noise robustness

With independent Gaussian observation noise of standard deviation \(0.4\) per latent coordinate, a nearest-source preprocessing step has a worst-case source identification error bounded by \(0.000611\), calculated using Gaussian pairwise error bounds.

The resulting bounds are

| Scheme | Brier bound |
|---|---:|
| Four-entry winner-preserving code | \(\leq0.00123\) |
| Eight-entry code attaining \(D\leq2.566\) | \(\geq0.2401\) |

The effect survives continuous observation noise and a graded proper scoring rule.

## 3. Two competing explanations

**H1 — Codebook reallocation destroys relational distinctions.**  
The higher-rate optimizer spends its additional centroids on reconstructing high-contrast appearance variation. It simultaneously consolidates low-energy examples that contain distinct answers.

**H2 — Ordinary quantizer training instability or insufficient calibration.**  
Local minima, dead codewords, poor probability calibration or decoder smoothing cause the apparent semantic decline. Globally optimal quantization with exact posterior inference should eliminate it.

The finite witness rejects H2 for this source distribution.

## 4. Decisive discriminating intervention

At exactly three bits per source, change only whether the eight-entry partition must refine the four-entry partition.

- **Unconstrained:** globally optimized eight-entry VQ.
- **Nested:** two-bit winner-preserving base code followed by one refinement bit.

Keep the encoder input, decoder capacity, channel realization, metadata and codebook lookup budget identical.

| Three-bit intervention | Distortion | Brier |
|---|---:|---:|
| Unconstrained partition | 2.5000 | 0.2500 |
| Nested partition | 4.1667 | 0 |

This distinguishes partition restructuring from ordinary channel or decoding failures.

A genuine progressive codec retaining the complete earlier token stream provides an important negative control.

## 5. Cheapest counterexample / killer classical baseline

Use a classical two-bit winner index plus one conditional scalar refinement bit.

It restores perfect semantics. The exact frontier establishes its unavoidable distortion cost.

MDS, Polar coding, differential coding, Gaussian smoothing, MBO, Potts MAP and logistic calibration cannot recover distinctions absent from the received source index. The receiver in the proof already has the true posterior. Arbitrary eight-symbol vector encoders are included in the optimization, which also covers scalar quantization alternatives.

**Kill criterion:** Reject the proposed neural transfer if an equal-rate conventional or nested quantizer restores the four-entry semantic performance while remaining within 10% of the eight-entry reconstruction distortion.

## 6. Ideal public dataset & falsification protocol

**Dataset:** [Microsoft FigureQA](https://www.microsoft.com/en-us/research/project/figureqa-dataset/).

- Select four-bar charts with a unique maximum.
- Obtain winner labels from numerical annotations.
- Stratify examples by maximum-to-runner-up margin and appearance variation.
- Train matched visual tokenizers at different dictionary sizes.
- Use chart-level paired bootstrap intervals.

**Primary metric:** calibrated four-class winner Brier score.

**Falsification:** Require at least a 20% distortion reduction accompanied by a Brier increase exceeding 0.03, with a positive lower 95% confidence bound. Reject the transfer hypothesis if the effect disappears under the nested-code intervention or optimized classical controls without the predicted distortion penalty.

---

# A2. A perfectly realistic generator that becomes less factually correct

## 1. Title & overturned intuition

**Improving the generated population distribution can force more factual errors on individual transmitted scenes.**

This is directly relevant to conditional diffusion and flow-matching decoders that use generative sampling to restore realistic source statistics.

The broad perception–distortion phenomenon is established in [Blau and Michaeli](https://proceedings.mlr.press/v97/blau19a.html). The proposed anomaly concerns an exact, discrete, verifiable factual consequence with a sharp rate-constrained bound.

## 2. Quantitative phenomenon & Python-verified prediction

Consider scenes containing between three and ten objects.

Write their true count as

\[
C=3+2J+B,
\]

where

\[
J\sim\mathrm{Uniform}\{0,1,2,3\},
\qquad B\sim\mathrm{Bernoulli}(1/4),
\]

independently.

The eight count probabilities are

\[
P_C=\frac1{16}(3,1,3,1,3,1,3,1).
\]

Transmit \(J\) using exactly two bits. No count residual or auxiliary metadata is transmitted.

A generative decoder produces

\[
\widehat C=3+2J+\widehat B,
\qquad \widehat B\sim\mathrm{Bernoulli}(q).
\]

Here \(q\) controls the strength of conditional generative sampling.

For \(0\le q\le1/4\),

\[
\operatorname{TV}(P_C,P_{\widehat C})=\frac14-q,
\]

while

\[
\mathbb E|C-\widehat C|
=\mathbb E(C-\widehat C)^2
=\frac14+\frac q2.
\]

### Exact results

| Sampling probability \(q\) | Count histogram TV ↓ | Count MAE ↓ | Exact-count accuracy ↑ |
|---:|---:|---:|---:|
| 0 | 0.2500 | **0.2500** | 75.00% |
| 0.0625 | 0.1875 | 0.28125 | 71.875% |
| 0.125 | 0.1250 | 0.3125 | 68.75% |
| 0.1875 | 0.0625 | 0.34375 | 65.625% |
| 0.25 | **0** | **0.3750** | 62.50% |

The final decoder reproduces the true count distribution exactly. Its factual error is 50% higher.

### Stronger result — optimal classical coding cannot remove the tradeoff

Let \(T=\operatorname{TV}(P_C,P_{\widehat C})\). For **every two-bit encoder and integer-output decoder**, including randomized designs, the following holds for \(p=1,2\):

\[
\boxed{
\mathbb E|C-\widehat C|^p
\geq \frac38-\frac T2
}
\]

over the relevant range \(0\leq T\leq1/4\).

The proposed sampling family attains the bound.

I verified the certificate by exhaustively searching all

\[
\binom84=70
\]

four-element reproduction alphabets for each loss.

For \(i=C-3\) and reproduction index \(j\), the certificate is

\[
\min_{|S|=4}
\sum_i P(i)
\min_{j\in S}
\left[
|i-j|^p-\frac12(j\bmod2)
\right]
=\frac14.
\]

Randomized encoders and decoders cannot improve this linear bound because they are mixtures of deterministic mappings.

This rules out a substantial class of classical explanations.

### Noise robustness

I also introduced a 10% probability of a one-object observation perturbation, split equally between \(+1\) and \(-1\) and clipped to the source range.

| Decoder | Histogram TV | Count MAE | Count MSE |
|---|---:|---:|---:|
| Modal reconstruction | 0.2500 | 0.30625 | 0.3625 |
| Generative reconstruction | 0.00625 | 0.421875 | 0.46875 |

Histogram fidelity improves dramatically while both graded factual losses worsen.

## 3. Two competing explanations

**H1 — Distribution matching requires factual reassignment.**  
The generator must reproduce rare count modes. When the bitstream does not identify which individual sources contained those modes, sampling assigns them to incorrect scenes.

**H2 — Posterior sampling is merely a suboptimal decision rule.**  
An optimal transport coupling, nonuniform scalar quantizer, calibrated decoder or class-balanced MAP estimator could reproduce the source histogram without increasing factual risk.

The global lower bound rejects H2 for the finite source.

## 4. Decisive discriminating intervention

Change only the conditional sampling strength \(q\), or its diffusion-decoder analogue.

Lock the following across conditions.

- Two-bit source representation
- Encoder and decoder weights
- Denoising-step count and compute
- Channel realization
- Initial random-number stream
- Metadata and conditioning information

Use a common uniform random variable \(U\) and set

\[
\widehat B=\mathbf1[U<q].
\]

This produces a paired intervention with identical randomness across sampling strengths.

The predicted slope is exactly

\[
\frac{d\,\mathrm{MAE}}{d\,\mathrm{TV}}=-\frac12.
\]

For a neural experiment, test whether the same negative relationship appears as the generated count distribution approaches the source distribution.

## 5. Cheapest counterexample / killer classical baseline

Use an optimal four-level scalar source code followed by a randomized histogram-matching lookup table, allowing arbitrary output couplings consistent with its received index.

This baseline is particularly dangerous because it can implement an effective generative prior without any neural network.

The exhaustive certificate already includes it.

Likewise, channel coding cannot improve the noiseless two-bit information budget. Smoothing, MBO, Potts inference and calibration are downstream mappings of the same observation and are covered by the decoder optimization.

**Kill criterion:** At two bits and histogram TV at most 0.02, demonstrate an independently evaluated integer-count MAE below

\[
0.375-0.5(0.02)=0.365.
\]

That would contradict the finite certificate under its stated distribution and indicate an implementation error or information leakage.

For the neural transfer, reject the hypothesis if a classical decoder matches the improved count histogram without a statistically significant increase in individual count error.

## 6. Ideal public dataset & falsification protocol

**Dataset:** [Stanford CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/).

- Use scene-graph object counts.
- Construct the specified alternating count prior through stratified sampling.
- Evaluate an additional unmodified-prior split to assess generality.
- Train a conditional diffusion or flow decoder from a constrained scene latent.
- For the cleanest initial experiment, generate structured scene graphs and render them, making reconstructed object counts directly auditable.

**Independent unit:** Scene, with all generations and questions belonging to that scene grouped together.

**Primary metric:** paired object-count MAE.

**Secondary metrics:** count MSE, exact-count accuracy and count-distribution TV.

**Falsification:** Require a reduction of at least 0.10 in histogram TV accompanied by an increase of at least 0.05 in count MAE after optimal classical decoding and calibration. Reject the neural generalization if the effect disappears.

The distinction between histogram realism and generic visual perceptual quality is important here. The proven claim concerns the distribution of a verifiable scene attribute.

---

# A3. Making packet loss less bursty can damage audio token identity

## 1. Title & overturned intuition

**Spreading packet losses more uniformly can improve pitch reconstruction MSE while making the transmitted note less identifiable.**

This targets the interaction between residual vector quantization, unequal protection and semantic identification in neural audio codecs such as [EnCodec](https://arxiv.org/abs/2210.13438).

## 2. Quantitative phenomenon & Python-verified prediction

Consider 32 equiprobable consecutive MIDI pitches, indexed by \(I\in\{0,\ldots,31\}\).

Represent each pitch by a three-stage residual decomposition

\[
I=16B+4C+D,
\]

with one-bit \(B\) and two-bit \(C,D\).

Transmit two three-bit packets

\[
P_1=(B,C),\qquad P_2=(B,D).
\]

Total transmitted cost is six bits per note. The most significant bit is deliberately protected twice.

Both packets have marginal erasure probability \(1/2\).

Let \(r\) determine erasure correlation.

| Reception event | Bursty, \(r=0.4\) | Spread, \(r=0.1\) |
|---|---:|---:|
| Both received | 0.4 | 0.1 |
| First only | 0.1 | 0.4 |
| Second only | 0.1 | 0.4 |
| Neither | 0.4 | 0.1 |
| Expected received bits | 3 | 3 |

The mean information transport budget is identical.

### Conventional reconstruction outcome

Under posterior-mean pitch estimation,

\[
\begin{aligned}
V_\varnothing&=85.25,\\
V_{P_1}&=1.25,\\
V_{P_2}&=20,\\
V_{P_1,P_2}&=0.
\end{aligned}
\]

Therefore

\[
D(r)=85.25r+10.625(1-2r).
\]

| Condition | Pitch MSE |
|---|---:|
| Bursty | 36.225 |
| Spread | **17.025** |

### Semantic outcome

To avoid a brittle exact-note threshold, represent the correct pitch using a graded target

\[
s_i=0.1e_{i-1}+0.8e_i+0.1e_{i+1},
\]

with padded boundary coordinates.

Measure squared error against the optimal conditional prediction of this target,

\[
R=\mathbb E\|s_I-\mathbb E[s_I\mid\text{received packets}]\|^2.
\]

This allows nearby semitones to receive partial credit.

| Condition | Pitch MSE ↓ | Graded pitch loss ↓ | Exact-note accuracy ↑ |
|---|---:|---:|---:|
| Bursty | 36.225 | **0.344391** | **46.25%** |
| Spread | **17.025** | 0.433910 | 30.31% |

Spreading losses improves pitch MSE by **53.0%** while worsening graded note identification by **26.0%**.

### Stronger separation against arbitrary packet coding

The globally optimal graded risk attainable from any single three-bit packet is

\[
R_8^*=\frac{173}{400}=0.4325.
\]

The zero-observation risk is

\[
R_\varnothing=\frac{3221}{5120}=0.6291015625.
\]

I computed the eight-cell optimum exactly using dynamic programming.

The graded target has nonnegative inner products that decrease with pitch separation. For any fixed cell size, consecutive pitches maximize within-cell similarity. Therefore optimizing over contiguous cells gives the global optimum, including arbitrary noncontiguous coding alternatives.

Every spread-loss scheme satisfies

\[
\begin{aligned}
R_{\text{spread}}
&\geq0.1R_\varnothing+0.8R_8^*\\
&=\boxed{0.40891015625}.
\end{aligned}
\]

Yet the explicit bursty scheme achieves

\[
R_{\text{bursty}}=0.344390625.
\]

This establishes a strict separation even after allowing the spread-loss competitor to redesign both three-bit packets and decode optimally.

The bound applies to a single independently coded note per deadline, without cross-note pooling.

### Noise robustness

Introduce a 10% chance of observing an adjacent semitone before encoding, with equal upward and downward perturbations and clipped boundaries.

Exact enumeration gives

| Condition | Noisy pitch MSE | Noisy graded loss |
|---|---:|---:|
| Bursty | 36.2784 | **0.383500** |
| Spread | **17.0934** | 0.454763 |

The noisy bursty scheme still beats the **clean-input lower bound** of 0.408910 for the spread-loss competitor.

I also widened the graded target to weights \((0.2,0.6,0.2)\). The strict separation survived, although its margin narrowed.

## 3. Two competing explanations

**H1 — Semantic identity depends disproportionately on complete residual information.**  
Partial descriptions frequently locate the correct pitch neighborhood, reducing squared error. Exact or near-exact identification benefits disproportionately from receiving all residual components together.

**H2 — The repeated base bit creates an inefficient classical multiple-description code.**  
An optimized MDS construction, differential mapping, nonuniform scalar quantizer or joint packet labeling should eliminate the reversal.

The single-packet information bound rejects H2 under the specified packet size and independently coded deadline.

## 4. Decisive discriminating intervention

Change only packet co-erasure correlation through interleaving.

Construct a fixed bank of erasure masks and use alternative pairings of transmission slots to create the two correlation conditions. Preserve each packet's marginal erasure count.

Keep fixed:

- Six transmitted bits per note
- Three bits per packet
- RVQ decomposition
- Redundancy allocation
- Total erasures and underlying channel trace
- Posterior decoder and compute
- Per-note deadline

The independent variable is the probability that residual descriptions survive together.

The predicted signatures have opposite slopes:

\[
\frac{dD}{dr}=64>0,
\]

\[
\frac{dR}{dr}
=0.6291015625-0.4325-0.495
=-0.2983984375.
\]

## 5. Cheapest counterexample / killer classical baseline

Allow a classical optimizer to redesign all 32 source labels into pairs of three-bit packets.

Grant it optimal posterior decoding, MDS-style redundancy, Gray or differential labeling, and optimal scalar quantization.

A surviving packet still has at most eight distinguishable values. The computed lower bound allows even a hypothetical decoder with perfect reconstruction whenever both packets survive.

Gaussian smoothing, MBO/Potts-style pitch regularization and logistic calibration cannot improve on the exact conditional expectation under the specified independent-note source.

**Kill criterion:** Find any independently coded six-bit scheme with the specified spread-loss law that attains graded risk at most 0.344391.

A cross-note block code is an important separate experimental control. If longer latency and joint coding eliminate the effect, the phenomenon should be reported as a short-deadline limitation.

## 6. Ideal public dataset & falsification protocol

**Dataset:** [Google Magenta NSynth](https://magenta.tensorflow.org/datasets/nsynth).

NSynth supplies individual notes with explicit MIDI pitch, instrument and velocity annotations.

- Select instruments covering a common 32-pitch range.
- Balance pitch and velocity within instruments.
- Train an RVQ tokenizer or evaluate a frozen tokenizer with controlled residual grouping.
- Compare matched erasure traces and identical payloads.
- Estimate pitch from the received representation and separately from decoded audio.

**Independent statistical unit:** Held-out instrument. Notes, velocities and channel repetitions are nested observations.

**Primary metric:** graded pitch-target squared loss.

**Secondary metrics:** semitone MSE, exact MIDI accuracy and posterior NLL.

**Falsification:** Require at least a 15% reduction in semitone MSE together with a 5% relative increase in graded pitch loss, with instrument-clustered confidence intervals excluding zero. Reject the practical hypothesis if optimized classical packet labeling removes the reversal.

---

# Python verification audit

The following are the principal computations actually performed in memory.

| Test | Verification method | Result |
|---|---|---|
| A1 global VQ optimum | Exact subset-partition dynamic programming | \(D_4=86/9,\ D_8=5/2\) |
| A1 semantic frontier | Exact rational joint optimization | \(D+(20/3)R\ge25/6\) |
| A1 observation robustness | Gaussian pairwise error calculation | Brier gap exceeds 0.238 |
| A2 universal two-bit bound | Exhaustive 70-alphabet search for each loss | Both certificates equal \(1/4\) |
| A2 count perturbation | Exact enumeration | MAE \(0.30625\rightarrow0.421875\) |
| A3 single-packet lower bound | Exact graded partition DP | \(173/400\) |
| A3 nonbinary robustness | Three different neighboring-pitch kernels | Reversal survives |
| A3 observation robustness | Exact enumeration of noisy inputs and erasures | \(0.383500<0.408910\) |

The classical defenses were handled through stronger optimization bounds rather than individual heuristic implementations. In particular, the analysis grants the receiver unrestricted posterior-optimal inference wherever applicable.

## Recommended priority

| Rank | Proposal | Research value | Main empirical risk |
|---|---|---|---|
| **1** | **A1 — VQ partition restructuring** | Directly challenges increasing visual vocabulary size | Real learned latents may avoid the constructed geometry |
| **2** | **A3 — Packet co-survival reversal** | Strong universal single-packet bound with realistic residual coding | Longer coding delays can change the result |
| **3** | **A2 — Distribution matching versus truth** | Sharp, interpretable factual-risk frontier | Broad perception–distortion tradeoffs are already established |

**My recommendation is to advance A1 and A3 first.** A1 offers a particularly clean source-side anomaly because it occurs before channel corruption, survives global vector-quantizer optimization, and suggests a concrete architectural intervention through nested semantic partitions. A3 supplies the strongest complementary communication result because an explicit bursty scheme outperforms the best possible lower bound for the competing spread-loss condition.