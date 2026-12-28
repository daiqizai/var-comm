# Round 3-A — Three structural counterexamples in semantic communication

I would prioritize the following three questions. Each attacks a different intuition, and each has a finite analytical witness that can be checked before training a neural network.

| Priority | Research question | Intuition overturned | Main mathematical object |
|---|---|---|---|
| **1** | Can more evidence make an exact generative reconstruction less informative? | Better conditional generation improves factual reliability | Posterior sampling operators |
| **2** | Can doubling the bit budget force an optimal encoder to forget its most important fact? | Optimal semantic representations improve progressively with rate | Non-nested optimal partitions |
| **3** | Can an optimal semantic transmission strategy become obsolete after receiving one additional transmission opportunity? | Better communication strategies compose monotonically | Bayesian evidence accumulation |

All three survive optimal Bayesian calibration. The second and third explicitly optimize over direct label coding. The first identifies a precise limitation of the generative reconstruction interface.

A necessary starting distinction is that additional information cannot increase optimal Bayes risk when the receiver retains its old observations and can ignore the new ones. Any genuine counterexample must identify **where that argument stops applying**. That is the central scientific issue in these proposals.

Throughout, log-loss uses base-2 logarithms, and binary Brier loss is \((Y-\hat p)^2\). All numerical results below come from analytical finite-state calculations, with no claimed experimental findings.

---

# Q1. Can a better generative reconstruction become worse evidence?

### 1. Common intuition and exact anomaly

Suppose a generative semantic receiver samples from the **exact conditional distribution** of the source given the received evidence.

A natural expectation is that improving the evidence should produce reconstructions that are both more factually accurate and more useful for downstream reasoning.

The counterexample simultaneously exhibits:

- More informative received evidence.
- An exactly correct generative prior and posterior.
- Perfect distributional realism at both communication qualities.
- Higher factual agreement between reconstruction and original.
- **Worse optimal log-loss and Brier score for recovering the original fact from the reconstruction.**

Even an infinitely capable downstream classifier cannot eliminate the inversion.

This is particularly relevant to diffusion and flow-matching receivers that deliver generated content to another model or human without retaining the original communication evidence.

### 2. Minimal mathematical witness

Let the source be \(X=(S,T,Y)\), with all variables taking values in \(\{-1,+1\}\). Use the uniform distribution over these six states.

| \(S\) | \(T\) | True fact \(Y\) |
|---:|---:|---:|
| +1 | +1 | +1 |
| +1 | −1 | +1 |
| +1 | −1 | −1 |
| −1 | +1 | +1 |
| −1 | +1 | −1 |
| −1 | −1 | −1 |

Consequently,

\[
\mathbb E[YS]=\mathbb E[YT]=\frac13,\qquad
\mathbb E[ST]=-\frac13.
\]

Both observations are individually informative about the fact, although they are negatively correlated with each other.

Consider two communication conditions.

- **Weak:** With probability \(3/4\), receive \(S\). Otherwise receive an erasure.
- **Strong:** With probability \(3/4\), receive \(S\). Otherwise receive \(T\).

The receiver knows which observation arrived. The weak observation is obtained from the strong observation simply by erasing every \(T\) observation.

The strong experiment therefore strictly dominates the weak experiment before generation.

Now generate exactly one reconstruction:

\[
X'\sim P(X\mid M),
\]

where \(M\) denotes the received observation. The downstream user sees the entire reconstructed record \(X'\), without its observation provenance.

**Step A — Generative realism is identical.**

By marginalization,

\[
P(X')=P(X)
\]

under both conditions. Even a perfect distributional discriminator cannot distinguish their reconstructed distributions.

**Step B — Factual agreement improves.**

Conditional independence of \(X\) and \(X'\) given \(M\) gives

\[
\mathbb E[YY']
=\mathbb E[\mathbb E[Y\mid M]^2].
\]

Therefore,

\[
P(Y'=Y):
\quad
\frac{13}{24}\longrightarrow\frac59.
\]

Factual agreement increases from \(54.17\%\) to \(55.56\%\).

**Step C — Optimal downstream inference deteriorates.**

The optimal downstream posterior mean is

\[
g(X')=\mathbb E[Y\mid X'].
\]

Direct calculation gives

\[
g_{\rm weak}(X')=\frac14S',
\]

\[
g_{\rm strong}(X')=\frac14S'+\frac1{12}T'.
\]

Because \(S'\) and \(T'\) are negatively correlated,

\[
\mathbb E[g_{\rm weak}^2]=\frac1{16},
\qquad
\mathbb E[g_{\rm strong}^2]=\frac1{18}.
\]

The optimal Brier risk is \((1-\mathbb E[g^2])/4\).

| Metric | Weak evidence | Strong evidence | Direction |
|---|---:|---:|---|
| Factual agreement | 54.17% | 55.56% | Improves |
| Optimal Brier ↓ | 0.234375 | 0.236111 | **Worsens** |
| Optimal log-loss ↓ | 0.954434 | 0.959344 | **Worsens** |
| Distributional divergence | 0 | 0 | Identical |

This is a strict inversion under two proper scoring rules.

Moreover, replacing \(3/4\) by an arbitrary observation probability \(p\), the Brier inversion occurs throughout the open region

\[
\boxed{\frac35<p<1.}
\]

It is not an isolated numerical coincidence.

### Why this is mathematically interesting

Define the posterior sampling operator

\[
Kf(x)=\mathbb E[\mathbb E[f(X)\mid M]\mid X=x].
\]

For a factual function \(f\),

- Source–reconstruction agreement depends on \(\langle f,Kf\rangle\).
- Subsequent recoverability under squared loss depends on \(\langle f,K^2f\rangle\).

More informative observations imply an ordering of the first quantities. Squaring positive operators does not generally preserve that ordering.

**The research opportunity is to characterize when posterior sampling destroys the ordering of communication experiments.**

That could become a substantial theoretical contribution connecting generative communication, Bayesian decision theory and semantic representation.

### 3. Competing mechanistic explanations

**H1 — Structural loss of observation provenance.**  
A generated record mixes information from incompatible conditional distributions. Additional evidence improves factual agreement while making the original evidence harder to infer from the sample.

**H2 — Ordinary generative miscalibration.**  
The phenomenon arises because a learned generator is inaccurate or a downstream classifier is insufficiently trained.

The exact posterior witness already excludes H2 in the finite setting.

### 4. Discriminating intervention

Keep every reconstruction unchanged. Reveal only the provenance indicator identifying whether the receiver observed \(S\), \(T\), or an erasure.

In this witness, the reconstruction preserves the observed coordinate exactly. Consequently, provenance plus reconstruction recovers the communication evidence.

H1 predicts that the inversion disappears for the optimal reader. The generated content, reconstruction agreement and marginal distribution remain unchanged.

Account for provenance overhead separately when comparing deployable communication systems.

### 5. Cheapest falsifier and lethal baseline

Start with exact enumeration of six states.

Compare:

- Exact posterior sampling.
- Direct transmission of the available observed bit.
- Direct transmission of its optimal posterior label prediction.
- Reconstruction plus provenance.
- Multiple posterior samples under a matched computational or storage budget.
- Temperature scaling and an unrestricted Bayesian lookup-table decoder.

The direct coding baseline is essential. Here the transmitter observes only the available sensor value, so it cannot transmit the unknown ground-truth label.

**Kill condition:** Abandon the proposed practical extension if realistic observation distributions never exhibit the inversion under optimal downstream decoding, or if retaining a negligible amount of provenance universally eliminates it.

The latter would still yield a useful design result, but would weaken the case for a large research program.

### 6. Ideal dataset, statistical unit and metrics

**First choice — [SNLI](https://nlp.stanford.edu/pubs/snli_paper.pdf).** Its validation process collected multiple individual judgments for premise–hypothesis pairs.

Construct a binary entailment task from three randomly selected judgments, conditioning initially on non-unanimous cases. Define the target as the three-vote majority and expose two randomly ordered votes as partial evidence. Balanced resampling produces the six-state witness exactly.

Then remove the artificial balancing and disagreement conditioning to test external validity.

**Second choice — [UCI Multiple Features](https://archive.ics.uci.edu/dataset/72/multiple%2Bfeatures).** It provides six distinct feature representations of the same handwritten digits. Use independently trained feature-specific predictors as the evidence sources and digit identity as factual ground truth.

- **Independent unit:** Original sentence pair or original handwritten character.
- **Primary metrics:** Bayes log-loss, Brier score, source–reconstruction agreement.
- **Secondary metrics:** Selective risk at fixed coverage, divergence from the source distribution, information recovered by provenance.

**My assessment:** This is the strongest candidate for a generative semantic communication researcher. It questions the scientific meaning of a better generative reconstruction even when conditional generation is theoretically perfect.

---

# Q2. Can doubling the bit budget force an optimal semantic encoder to forget its most important fact?

### 1. Common intuition and exact anomaly

Rate-adaptive semantic communication often assumes that a low-rate representation captures the essential semantics, while additional bits progressively introduce secondary details.

Consider instead a sender that knows several facts but must transmit its representation **before learning which fact the receiver will request**.

The anomaly is unusually strong:

> Every globally optimal one-bit encoder preserves the most frequently requested fact perfectly. Every globally optimal two-bit encoder makes that same fact completely unrecoverable.

The overall semantic objective improves substantially. The lost fact was explicitly included in the training objective at both rates.

### 2. Minimal mathematical witness

Let \(A,B,C\) be independent fair bits. Define

\[
D=B\oplus C.
\]

The receiver subsequently requests one of four facts.

| Query | Probability |
|---|---:|
| \(A\) | \(4/13\) |
| \(B\) | \(3/13\) |
| \(C\) | \(3/13\) |
| \(D\) | \(3/13\) |

The encoder observes all three independent bits before transmission. The query is independently drawn afterward.

For a message \(M\), minimize the expected proper loss

\[
R(M)=\frac1{13}
\left[
4L(A\mid M)+3L(B\mid M)
+3L(C\mid M)+3L(D\mid M)
\right].
\]

Use either conditional entropy or Brier loss normalized by multiplying by four, so that an unknown fair bit costs one.

#### One-bit optimum

Encode \(M=A\).

The optimal risk is

\[
R_1^\star=\frac9{13}.
\]

To see why this is globally optimal, represent the four facts as signed variables. They are mutually orthogonal, despite the deterministic parity relation.

A binary message provides only one nonconstant direction in the space of functions of the message. Bessel's inequality bounds the sum of explained variances of the four facts by one.

The maximum possible weighted gain is therefore four, attained only by preserving \(A\).

For log-loss, the inequality

\[
h_2(q)\geq4q(1-q)
\]

extends the same lower bound, with equality for the proposed encoder.

#### Two-bit optimum

Encode

\[
M=(B,C).
\]

This reveals \(B,C,D\) perfectly while retaining zero information about \(A\).

The resulting risk is

\[
R_2^\star=\frac4{13}.
\]

Here is a short global optimality certificate.

View the eight possible source states as four-dimensional fact vectors \((A,B,C,D)\), equipped with weighted Hamming distance using weights \(4,3,3,3\).

- Changing only \(A\) costs four.
- Changing \((B,C)\) necessarily changes two of \(B,C,D\), costing at least six.

Thus the unique nearest neighbor of every state is its counterpart differing only in \(A\).

A partition into four messages minimizes within-cell normalized Brier risk by pairing precisely these four nearest-neighbor pairs. The same entropy inequality certifies log-loss optimality.

I also checked all \(2^8\) one-bit maps and \(4^8\) two-bit maps by finite enumeration.

| Quantity | Optimal 1 bit | Optimal 2 bits |
|---|---:|---:|
| Encoded information | \(A\) | \(B,C\) |
| Expected log-loss | \(9/13\) | \(4/13\) |
| \(I(A;M)\) | 1 bit | **0 bits** |
| Log-loss for \(A\) | 0 | **1** |
| Ordinary Brier for \(A\) | 0 | **0.25** |
| Accuracy for \(A\) | 100% | **50%** |

The best two-bit encoder constrained to preserve \(A\) achieves only

\[
R_{2,\mathrm{preserve}\ A}^\star=\frac6{13}.
\]

Hence preserving the original semantics has an exact, unavoidable cost of

\[
\boxed{\frac2{13}}
\]

in expected normalized loss.

This phenomenon persists whenever the query weights are \(a,b,b,b\) with \(b<a<2b\).

### Why this is mathematically interesting

The two-bit representation unlocks a group of complementary facts. Its semantic value exceeds the combined value suggested by their individual one-bit contributions.

This creates a conflict between three objectives:

1. Optimal semantic utility at every rate.
2. Progressive representation refinement.
3. Guaranteed preservation of previously available facts.

The example proves that these objectives cannot always be achieved simultaneously.

### 3. Competing mechanistic explanations

**H1 — Complementarity between semantic facts.**  
Groups of facts become disproportionately valuable when enough bits are available to represent their shared structure. The optimal encoder therefore reorganizes its representation.

**H2 — Suboptimal optimization or accidental objective mismatch.**  
The higher-rate encoder forgets \(A\) because of poor training, unequal loss weights or insufficient model capacity.

The witness uses the same proper objective and globally optimal encoders at both rates.

### 4. Discriminating intervention

Replace the parity relation with

\[
D=B\oplus C\oplus N,\qquad
N\sim\operatorname{Bernoulli}(\epsilon).
\]

Sweep \(\epsilon\) from zero to \(1/2\). Give the encoder access to all four facts.

This intervention preserves every individual fact's marginal distribution, every pairwise independence relation and every query weight. It selectively destroys higher-order dependence.

H1 predicts a transition from discarding \(A\) to retaining it as the complementary value of encoding \(B,C\) disappears.

At \(\epsilon=1/2\), all four facts are independent, and an optimal two-bit encoder retains \(A\) alongside one other fact under log-loss.

### 5. Cheapest falsifier and lethal baseline

The strongest baseline is **exhaustive equal-bit direct coding of the entire label vector**. That is already the optimization performed in the witness.

Additional comparisons should include:

- An optimal progressively refinable code.
- Independent rate-specific encoders.
- A shared encoder with nested prefixes.
- A query-aware encoder that learns the query before transmission.
- Optimal conditional-probability decoding and temperature scaling.

The query-aware baseline is an important boundary case. If the query is known beforehand, a single bit answers it perfectly.

**Kill condition:** Reject the broader hypothesis if higher-order dependence does not predict representation reorganization on realistic query families, or if optimal progressive coding incurs negligible utility loss across the relevant rates.

### 6. Ideal dataset, statistical unit and metrics

**First choice — [dSprites](https://github.com/google-deepmind/dsprites-dataset).** The dataset contains controlled combinations of ground-truth generative factors.

Construct three balanced binary attributes using position and scale, and define a fourth relational question using two attributes. For example, whether the object lies in one of two diagonally opposite image quadrants.

The encoder initially receives ground-truth factors, followed by a second experiment using images alone. This separates representation limitations from visual recognition errors.

- **Independent unit:** A distinct underlying factor configuration, grouping repeated renderings and queries.
- **Primary metrics:** Per-query conditional entropy and Brier score, total weighted risk.
- **Structural metrics:** Information lost about previously recoverable facts, minimum cost of nested coding, rate-dependent changes in optimal partitions.

### Long-term research question

Can we characterize source distributions and semantic query families for which optimal representations must be nested, and derive a minimum price for imposing semantic preservation when they are not?

This offers a direct theoretical foundation for rate-adaptive DeepJSCC, progressive visual tokenization and scalable semantic codecs.

**My assessment:** The cleanest mathematical proposal and the easiest to explain to an advisor in three minutes.

---

# Q3. Can the best semantic transmission strategy reverse repeatedly as the deadline changes?

### 1. Common intuition and exact anomaly

Suppose one semantic transmission option has:

- Higher capacity.
- Lower one-use classification error.
- Better one-use log-loss and Brier score.
- A better asymptotic reliability exponent.

It seems reasonable to prefer that option consistently, especially when multiple transmission opportunities become available.

Nevertheless, the optimal choice can alternate as follows.

| Available transmissions | Optimal strategy |
|---:|---|
| 1 | C |
| 2 | C + E |
| 3 | C + C + C |
| 4 | C + C + C + E |
| 5 | C + C + C + C + C |

An additional transmission opportunity causes the optimal strategy to **remove a previously optimal transmission modality**.

This occurs while transmitting the actual ground-truth label with exact Bayesian decoding.

### 2. Minimal mathematical witness

Let the source be one balanced binary fact \(Y\). The sender knows \(Y\) exactly.

There are two available equal-cost observation mechanisms.

- **C — Confusable evidence:** Returns the true bit with probability \(0.99\), otherwise silently flips it.
- **E — Erasable evidence:** Returns the correct bit with probability \(0.78\), otherwise explicitly abstains.

These are abstract semantic observation channels. No physical-layer design is required.

The encoder chooses its allocation before communication, independently of \(Y\), without feedback. Outcomes are conditionally independent.

For one use:

| Metric | C | E |
|---|---:|---:|
| Capacity | 0.9192 | 0.78 |
| Bayes error | 0.01 | 0.11 |
| Optimal log-loss | 0.08079 | 0.22 |
| Optimal Brier | 0.00990 | 0.055 |

C is substantially better by every listed one-use criterion.

Let \(H_k\) and \(B_k\) be the optimal log-loss and Brier risk from \(k\) independent C observations.

If \(n-k\) observations use E, then any successful E observation identifies \(Y\) perfectly. Otherwise only the C observations remain.

Consequently,

\[
R_{\log}(n,k)=0.22^{n-k}H_k,
\]

\[
R_{\mathrm{Brier}}(n,k)=0.22^{n-k}B_k.
\]

These expressions require only a binomial sum. For \(j\) positive observations among \(k\),

\[
q_{k,j}
=
\frac{0.99^j0.01^{k-j}}
{0.99^j0.01^{k-j}+0.01^j0.99^{k-j}}.
\]

Average \(h_2(q_{k,j})\) or \(q_{k,j}(1-q_{k,j})\) under the corresponding observation probabilities.

#### Two transmissions

| Allocation | Log-loss ↓ | Brier ↓ |
|---|---:|---:|
| CC | 0.021270 | 0.005050 |
| **CE** | **0.017774** | **0.002178** |
| EE | 0.048400 | 0.012100 |

The inferior one-use mechanism becomes valuable.

#### Three transmissions

| Allocation | Log-loss ↓ | Brier ↓ |
|---|---:|---:|
| **CCC** | **0.002421** | **0.000295** |
| CCE | 0.004679 | 0.001111 |
| CEE | 0.003910 | 0.000479 |
| EEE | 0.010648 | 0.002662 |

The previously optimal E mechanism disappears.

Exact enumeration gives the alternating pattern through five transmissions shown above.

The mechanism is that two equally reliable C observations can contradict each other and leave the posterior exactly at \(1/2\). A third observation resolves that ambiguity. E offers a different form of information because a successful observation eliminates ambiguity altogether.

Both proper scoring rules capture the effect. Majority-vote tie-breaking plays no role.

### 3. Competing mechanistic explanations

**H1 — Complementarity in posterior uncertainty.**  
The value of an additional semantic observation depends on the distribution of uncertainty left by previous observations. Comparing modalities through individual reliability summaries misses this interaction.

**H2 — A voting or confidence-calibration artifact.**  
The apparent benefit of the weaker modality is caused by a poor fusion heuristic or arbitrary treatment of contradictory observations.

The calculation already uses exact posterior fusion, excluding the simplest version of H2.

### 4. Discriminating intervention

Break the symmetry of evidence strengths while keeping their individual distributions fixed.

Give each C observation a known crossover probability drawn from \(\{0.001,0.019\}\), equally often.

Compare two pairing policies:

- **Matched reliability:** Pair strong with strong, and weak with weak.
- **Complementary reliability:** Pair strong with weak.

The marginal reliability distribution of each transmission remains identical. Only the pairing changes.

For two C observations, exact Bayesian calculation gives:

| Pairing policy | Optimal log-loss | Optimal Brier |
|---|---:|---:|
| Matched reliability | 0.021963 | 0.005090 |
| Complementary reliability | 0.005969 | 0.000952 |

The corresponding CE baseline has log-loss \(0.016192\) and Brier \(0.002160\) under either policy.

Thus the preferred allocation reverses under both scores, even though every individual observation has the same marginal quality across the two policies.

This is a particularly clean causal intervention.

### 5. Cheapest falsifier and lethal baseline

Enumerate all allocations up to a small deadline, with optimal Bayesian fusion.

The transmitter already knows the true label and communicates it directly. For a binary input and binary fact, an informative deterministic one-use encoder can only transmit the fact or its complement. Constant mappings are uninformative. Consequently, arbitrary direct binary coding cannot rescue the weaker allocation under the specified model.

Compare against:

- Best homogeneous repetition.
- Best heterogeneous allocation.
- Greedy selection by one-use mutual information.
- Optimal temperature scaling and full Bayesian fusion.
- Feedback-enabled adaptive policies as a separate extension.

**Kill condition:** Abandon the practical hypothesis if the reversal disappears under modest heterogeneity, imperfect erasure detection, or realistic evidence correlations, and a simple scalar reliability ranking becomes uniformly competitive.

### 6. Ideal dataset, statistical unit and metrics

**First choice — [Speech Commands](https://docs.pytorch.org/audio/stable/generated/torchaudio.datasets.SPEECHCOMMANDS.html).** It provides utterance labels and speaker identifiers.

Use a balanced pair of commands. Begin with oracle labels, then construct two semantic evidence mechanisms using calibrated speech representations.

- A dense predictor that always returns an answer.
- A selective predictor that either supplies an answer or explicitly abstains.

Measure their empirical conditional distributions, including undetected errors and correlated failures. Test whether the finite-state prediction transfers to these distributions.

- **Independent unit:** Speaker, with utterances and simulated communication repetitions clustered within speaker.
- **Primary metrics:** Deadline-conditioned log-loss, Brier score and optimal allocation.
- **Secondary metrics:** Risk–coverage curves, posterior ambiguity probability and regret from greedy allocation.

### Long-term research question

What properties of semantic uncertainty determine whether different communication modalities are substitutes or complements across deadlines?

This could develop into a source-side theory of selecting between uncertain semantic tokens, verified semantic statements, abstaining classifiers and additional evidence requests.

**My assessment:** The strongest explicit channel-adaptation story, although its research value depends on demonstrating effects beyond the idealized binary mechanisms.

---

# Final recommendation

| Criterion | Q1 — Posterior sampling | Q2 — Semantic forgetting | Q3 — Evidence allocation |
|---|---|---|---|
| Counterintuitive strength | Very high | Very high | High |
| Mathematical cleanliness | High | Very high | Very high |
| Generative AI relevance | Very high | High | Moderate |
| Explicit channel adaptation | High | High | Very high |
| Resistance to direct coding | Conditional on reconstruction interface | Very high | Very high |
| Cheapest initial validation | Six-state enumeration | Eight-state enumeration | Binomial calculation |
| Main research risk | Provenance fixes the problem cheaply | Real semantic dependencies lack sufficient complementarity | Idealized observation mechanisms |

## Which one would I pursue?

**Q1 as the main scientific direction, with Q2 as the strongest independent alternative.**

The three-minute advisor pitch for Q1 would be:

> Imagine improving a communication channel and using a perfect generative receiver. The reconstructed content becomes more often factually correct. Its distribution remains exactly realistic. Yet another optimal AI reading that reconstruction becomes less able to determine what was originally true.
>
> We can already prove this using six source states. The research question is when generative reconstruction preserves the decision value of transmitted evidence, when it reverses that ordering, and how much additional information is necessary to prevent the reversal.

That establishes a research program around **the decision-theoretic limits of generative semantic communication**, with a clear connection to channel adaptation and substantial room for theoretical characterization and generative-model experiments.

One important qualification applies to all three proposals. The finite witnesses establish mathematical existence. Their novelty relative to prior literature and their prevalence in realistic semantic systems remain open research questions. Those should be the next screening criteria before committing to a multi-year direction.