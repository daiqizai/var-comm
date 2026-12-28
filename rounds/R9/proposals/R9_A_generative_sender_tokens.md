# R9-A — Sender-Side High-Cost Semantics in Generative Source Models

**Central research hypothesis:** The semantic cost of a source symbol depends on how the generative decoder uses it, which other symbols survive, and which alternative reconstruction it induces. Consequently, semantic importance may be conditional, non-additive, and even negative.

I would investigate four distinct mechanisms.

| Proposal | Source model | Central phenomenon | Sender-side decision |
|---|---|---|---|
| **A1** | VAR | Cross-scale error amplification | Which tokens must arrive before generation? |
| **A2** | Audio RVQ | Negative marginal semantic value | Which surviving refinements should be omitted? |
| **A3** | VQGAN | Context-dependent semantic codebook geometry | Which token substitutions are tolerable? |
| **A4** | Rectified Flow | Finite-perturbation trajectory sensitivity | Which continuous latent refinements deserve bits? |

The numerical predictions below are **proposed falsification thresholds**, not reported experimental results. All four investigations use fixed-length source messages, equal transmission energy, shared pretrained models, and explicitly charged selection metadata. Ground-truth annotations are reserved for evaluation.

---

## A1. When a Visual Token Arrives Too Late — Cross-Scale Semantic Amplification

### 1. Scientific question

Can a visually insignificant VAR token become indispensable because its absence during next-scale prediction commits the generator to an incorrect object layout that subsequent restoration cannot repair?

### 2. Phenomenon and quantitative prediction

[VAR](https://arxiv.org/abs/2404.02905) generates progressively finer token maps conditioned on previous scales. Its original tokenizer uses a 4,096-entry codebook, requiring 12 bits per fixed-length token.

Consider transmitting scales of sizes \(1,2,3,4,5,6\), totaling

\[
B=12(1+4+9+16+25+36)=1,092\text{ bits}.
\]

The receiver generates the remaining scales.

**Prediction:** Among tokens matched for scale, frequency, and direct reconstruction damage, the highest-risk 10% produce at least three times the object-count or spatial-relation error of the remaining tokens when temporarily unavailable during generation.

A token can be almost invisible in direct reconstruction yet determine whether a second object appears.

### 3. Competing explanations

- **H1 — Generative amplification.** Particular tokens control competing structural interpretations. Their absence redirects multiple subsequent scales toward a different scene hypothesis.
- **H2 — Conventional coarse-scale importance.** Early tokens simply carry more image energy, larger spatial support, or rarer information. Scale-based UEP and direct distortion weighting explain the damage.

Recent [VAR error-propagation research](https://arxiv.org/abs/2605.24843) already motivates studying cascades. The deeper question here is whether their **source-specific factual consequences** can be isolated and predicted.

### 4. Decisive discriminating intervention

Choose two same-scale tokens \(a,b\), matched for direct reconstruction damage. Give the sender one early transmission slot and one delayed slot.

| Condition | Available during generation | Restored before final image decoding |
|---|---|---|
| A | Token \(a\) | Token \(b\) |
| B | Token \(b\) | Token \(a\) |

The missing token is provisionally predicted. Generated finer scales are retained when the delayed token arrives.

Both conditions eventually receive **exactly the same source tokens**, with identical bits, energy, generation steps, and random seeds. Only transmission order changes.

Estimate each token's amplification using

\[
A_i=D_{\mathrm{fact}}(\text{delayed }i)
-D_{\mathrm{fact}}(\text{all available early}).
\]

- **Supports H1:** Large, reproducible differences remain after matching direct damage, and disappear when descendants are regenerated after restoration.
- **Supports H2:** Scale and direct distortion explain the differences, leaving no useful residual ranking.

### 5. Cheapest counterexample / killer baseline

Rank tokens using the norm of their upsampled residual contribution to the VQ decoder, combined with scale and token surprisal.

If this inexpensive score matches sender-side counterfactual VAR rollouts in held-out factual accuracy, the proposed amplification-aware scheduling mechanism loses its justification.

### 6. Dataset and objective metric

**[CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/)** provides ground-truth scene graphs, object attributes, counts, and spatial relationships.

Use a domain-trained VAR prior and evaluate:

- Exact object-count accuracy.
- Left/right and front/behind relation accuracy.
- Object insertion and deletion rates.
- Scene-graph edit distance.

Validate the scene parser independently and manually audit disagreements.

**Potential contribution:** A sender that schedules tokens according to their causal influence on generated descendants, even when every source token eventually arrives.

---

## A2. Can Receiving More Correct Audio Tokens Make Speech Less Intelligible?

### 1. Scientific question

Can an accurately received RVQ refinement become semantically harmful when an earlier residual codebook is missing, making deliberate omission preferable to transmission?

### 2. Phenomenon and quantitative prediction

In [EnCodec](https://arxiv.org/abs/2210.13438) and [DAC](https://arxiv.org/abs/2306.06546), successive quantizers encode residuals left by previous quantizers.

For three RVQ stages,

\[
\hat z=q_1+q_2+q_3,\qquad
q_3=Q_3(z-q_1-q_2).
\]

If \(q_2\) disappears, the decoder receives \(q_1+q_3\), although \(q_3\) was selected under a different residual condition.

Define the conditional semantic value

\[
V(3\mid S)=L_{\mathrm{word}}(S)
-L_{\mathrm{word}}(S\cup\{3\}).
\]

**Prediction:** In at least 10% of selected phonetic transition windows, adding the correct third-stage tokens increases word or phoneme error when the second stage is absent, while helping when it is present.

The effect should concentrate around short consonant and voicing transitions.

### 3. Competing explanations

- **H1 — Residual incompatibility.** Later codewords interact with earlier codewords through nonlinear waveform synthesis. A surviving refinement can push reconstruction toward an incorrect phonetic interpretation.
- **H2 — Ordinary residual energy and decoder mismatch.** Apparent harm follows from residual-vector cancellation, spectral distortion, an unfamiliar dropout pattern, or ASR decision thresholds. Standard prefix transmission is sufficient.

### 4. Decisive discriminating intervention

Use an EnCodec-style 24 kHz codec with 75 frames per second and 10 bits per codeword. Construct a one-second, approximately **1,500-bit** message.

Select two matched six-frame windows \(A,B\). Send stage one everywhere, stage two everywhere except \(A\), and six stage-three tokens.

| Condition | Window A | Window B |
|---|---|---|
| Aligned refinement | \(q_1\) | \(q_1+q_2+q_3\) |
| Misaligned refinement | \(q_1+q_3\) | \(q_1+q_2\) |

Reverse the assignments across trials. Match phonetic difficulty and residual energy. Train the decoder with both mask patterns to remove unfamiliar-mask effects.

As a diagnostic, gate the already received \(q_3\) on and off without changing the transmitted message. Compare actual synthesis against an additive waveform approximation that preserves the individual waveform contributions.

- **Supports H1:** Harmful refinements occur significantly more frequently without \(q_2\), exceeding what additive waveform synthesis predicts.
- **Supports H2:** Energy-based predictions and additive synthesis reproduce the effect, or mask-aware training eliminates it.

### 5. Cheapest counterexample / killer baseline

**Strict RVQ prefix truncation:** discard every refinement following the first missing stage and redistribute its bits to intact windows.

If this rule matches a learned, content-dependent compatibility policy, there is little practical reason to model source-specific interactions.

### 6. Dataset and objective metric

**[Google Speech Commands](https://arxiv.org/abs/1804.03209)** provides short, labeled utterances suitable for controlled fixed-budget experiments.

Measure:

- Exact spoken-command accuracy.
- Targeted confusion rates, including *go/no* and *three/tree*.
- Negative marginal-value frequency.
- Phoneme error rate on a supplementary phoneme-annotated corpus.

Confirm critical recognition reversals using independent recognizers and blinded listening tests.

**Potential contribution:** A conditional semantic rate-distortion theory in which the marginal value of a correct source symbol can have either sign.

---

## A3. The Semantic Nearest Neighbor of a Visual Codeword Changes with Its Surroundings

### 1. Scientific question

Can the same VQ codeword substitution be harmless in one image context and change a factual digit in another, even when its latent displacement and transmission error are identical?

### 2. Phenomenon and quantitative prediction

[VQGAN](https://arxiv.org/abs/2012.09841) reconstructs images from discrete visual codewords using a spatially coupled nonlinear decoder.

Conventional codebook protection might assign substitution cost

\[
d(i,j)=\|e_i-e_j\|^2.
\]

Instead, consider

\[
C(i,j\mid c)
=
\Pr\!\left[
f(D(c,j))\neq y
\mid f(D(c,i))=y
\right],
\]

where \(c\) denotes surrounding tokens and \(y\) is the factual label.

A short stroke substitution might complete an **8** from a **3** in one context and merely change background texture elsewhere.

**Prediction:** At 640–1,280 bits per image, frequently occurring substitution pairs exhibit at least fivefold variation in factual error across contexts. Moreover, the safest alternative codeword reverses across contexts.

### 3. Competing explanations

- **H1 — Context-dependent semantic geometry.** The nonlinear decoder composes neighboring features, changing which codeword substitutions preserve factual identity.
- **H2 — Static geometry plus local saliency.** Codebook distance, frequency, edge strength, foreground location, and distance to a classifier boundary explain the observed variation. A globally optimized index assignment suffices.

### 4. Decisive discriminating intervention

Use a 1,024-entry codebook and an \(8\times8\) token grid, giving 640 bits.

Select a central codeword \(i\) and two approximately equidistant alternatives \(j,k\). Find naturally occurring contexts \(c_1,c_2\) with the same central codeword and matched local image statistics.

Force the same single-symbol corruption in each context. Test whether

\[
C(i,j\mid c_1)<C(i,k\mid c_1),
\]

while

\[
C(i,j\mid c_2)>C(i,k\mid c_2).
\]

The key statistic is the **prevalence of reproducible ranking reversals**.

For the communication experiment, compare a static bit-label assignment with context-conditioned permutations determined from previously received, common neighboring tokens. Both use identical codeword lengths and bit-flip probabilities, with no uncharged context signaling.

- **Supports H1:** Ranking reversals persist after matching and are predictable from shared context. Context-conditioned labeling improves factual accuracy.
- **Supports H2:** A single global substitution-cost matrix plus local saliency predicts the rankings equally well.

### 5. Cheapest counterexample / killer baseline

Construct an additive image decoder by replacing each substitution with its average pixel-difference template. Retain the original OCR evaluation.

This catches apparent context dependence created solely by nonlinear OCR thresholds.

Also compare against a globally optimized semantic index assignment trained directly on OCR errors. It is a substantially stronger baseline than arbitrary binary or Gray labeling.

### 6. Dataset and objective metric

**[SVHN](https://arxiv.org/abs/1312.6082)** provides real-world house numbers with digit labels.

Measure:

- Exact house-number string accuracy.
- Character error rate.
- Single-digit substitution probability.
- Context-conditioned ranking-reversal frequency.

Count only corruption-induced errors separately from errors already present in clean codec reconstruction.

**Potential contribution:** A source-dependent semantic confusion geometry that determines which substitutions the sender should make likely under unavoidable bit errors.

---

## A4. When Local Sensitivity Fails — Finite-Bit Semantic Instability in Rectified Flow

### 1. Scientific question

Can two latent refinements with identical first-order predicted importance have radically different factual consequences because finite quantization perturbations evolve differently along a nonlinear generative trajectory?

### 2. Phenomenon and quantitative prediction

Consider a conditional [Rectified Flow](https://arxiv.org/abs/2209.03003) decoder driven by a compressed source representation \(c\):

\[
\frac{dx_t}{dt}=v_\theta(x_t,t;c),
\qquad \hat x=G(c).
\]

A conventional sensitivity-aware sender might allocate bits according to

\[
S_{\mathrm{local}}(\delta)=\|J_G(c)\delta\|^2.
\]

At low rates, the actual perturbation can be too large for this approximation.

Consider a 128-dimensional source representation quantized at four bits per dimension, yielding a **512-bit base message**.

**Prediction:** At two to four bits per dimension, matched perturbations with similar local sensitivity exhibit at least threefold differences in chart-ranking error. This discrepancy shrinks substantially as quantization becomes finer.

A chart can remain visually convincing while its tallest bar changes identity.

### 3. Competing explanations

- **H1 — Nonlinear trajectory divergence.** Finite conditioning errors redirect the flow toward different plausible structural outputs. Local endpoint sensitivity systematically misranks some refinements.
- **H2 — Ordinary continuous sensitivity.** Latent variance, task-aware Jacobians, and proximity to a factual decision boundary explain the errors. Local sensitivity-based bit allocation is sufficient.

### 4. Decisive discriminating intervention

Partition the 128-dimensional representation into eight groups of 16 coordinates.

Transmit the 512-bit base plus one additional refinement bit for each coordinate in one selected group and a three-bit group identifier:

\[
B=512+16+3=531\text{ bits}.
\]

Match candidate groups for quantization energy, local endpoint sensitivity, and first-order predicted change in the chart's numerical margin.

Evaluate two versions of the same decoder:

1. The original nonlinear flow.
2. Its first-order variational dynamics along the same base trajectory, preserving the final image decoder and factual evaluator.

Both receive identical messages and use the same initial noise and integration schedule.

- **Supports H1:** Refinement rankings reverse under full nonlinear dynamics, with discrepancies growing as quantization becomes coarser.
- **Supports H2:** Linearized dynamics correctly predict which refinements prevent factual errors across the bitrate sweep.

Check solver convergence separately to exclude numerical integration artifacts.

### 5. Cheapest counterexample / killer baseline

Use task-aware Jacobian bit allocation with a second-order finite-difference correction.

If this inexpensive approximation matches full counterfactual trajectory rollouts, a costly trajectory-aware sender is unnecessary.

An affine conditional-flow synthetic model provides an immediate negative control because its endpoint linearization is exact.

### 6. Dataset and objective metric

**[FigureQA](https://arxiv.org/abs/1710.07300)** provides synthetic charts with underlying numerical values and plot-element bounding boxes, allowing geometric verification without relying exclusively on a learned visual-language evaluator.

Start with vertical bar charts and measure:

- Exact identity of the maximum and minimum bars.
- Pairwise numerical ordering accuracy.
- Normalized bar-height error.
- Frequency of ranking inversions as a function of the true numerical margin.

**Potential contribution:** A finite-rate theory of generative latent importance that establishes when local differential sensitivity ceases to be reliable.

---

# Research prioritization

| Criterion | A1 — VAR | A2 — RVQ | A3 — VQGAN | A4 — Flow |
|---|---|---|---|---|
| Scientific originality potential | High | Very high | High | Very high |
| Clean causal identification | Excellent | Excellent | High | High |
| Initial experimental cost | Medium | Low | Low–medium | High |
| Resistance to conventional UEP explanations | High | Very high | Medium | High |
| Mathematical depth | High | High | High | Very high |
| Main research risk | Existing cascade literature | Missing-stage training artifacts | Classical index assignment | Jacobian baseline succeeds |

## My recommendation

**Start with A2, pursue A1 as the primary visual investigation, and reserve A4 for the deeper theoretical direction.**

A2 offers the sharpest inexpensive falsification. Its central claim challenges the assumption that receiving an additional correct source symbol always improves reconstruction under a fixed generative decoder.

A1 offers a particularly clean communication experiment because the receiver ultimately obtains identical source information in both conditions.

A4 has the greatest mathematical ceiling, provided finite-rate effects genuinely survive strong local sensitivity baselines.

Across all four, the common scientific object is the conditional marginal semantic value

\[
\boxed{
V(i\mid S,x)
=
\mathbb E\!\left[
L_{\mathrm{fact}}(x,\hat x_S)
-
L_{\mathrm{fact}}(x,\hat x_{S\cup\{i\}})
\right].
}
\]

The larger research opportunity is to establish **when this quantity cannot be approximated adequately by a fixed, independent importance weight per symbol**, and to identify the generative mechanisms responsible for that failure.