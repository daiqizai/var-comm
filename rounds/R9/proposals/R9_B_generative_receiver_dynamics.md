# R9-B — Generative Receiver Dynamics

Four independent research directions, developed from first principles and public scientific literature. The predictions below are **proposed hypotheses**, with analytical toy models where possible. None are presented as experimental findings.

| Proposal | Generative paradigm | Central scientific phenomenon |
|---|---|---|
| B1 | Diffusion reverse ODE/SDE | Irreversible suppression of rare factual evidence |
| B2 | Visual autoregressive decoding | Self-reinforcing cross-scale hallucination |
| B3 | Rectified Flow | Joint factual inconsistency despite calibrated marginal uncertainty |
| B4 | Generative speech reconstruction | Confident errors concealed by within-model sampling agreement |

**Common experimental contract.** Every paired intervention uses identical received bits, channel realization, available side information, model weights, sampling budget and neural function evaluations (NFE), unless the intervention explicitly concerns model identity. Auxiliary computations are matched across arms. Clean source annotations are reserved for evaluation.

A fundamental limit applies throughout. If corruption and genuine novelty induce identical received-data distributions, no receiver can distinguish them reliably. The scientific target is the **additional factual risk introduced by generative dynamics beyond this unavoidable ambiguity**.

---

## B1. When does diffusion permanently overwrite a rare fact?

### 1. Scientific question

Can the temporal ordering of equally strong contradictory evidence cause a diffusion receiver to switch between preserving and suppressing a rare factual attribute, even when the total received evidence remains unchanged?

### 2. Phenomenon and quantitative prediction

Consider a binary fact \(F\), with rare-event prior \(\pi\ll 0.5\), and received evidence with log-likelihood ratio \(L\).

The ideal posterior satisfies

\[
\operatorname{logit}P(F=1\mid y)
=\log\frac{\pi}{1-\pi}+L.
\]

Introduce two opposing evidence contributions \(+d,-d\) at different reverse-time steps, keeping their sum zero.

Predict a **primacy-to-recency reversal** as conflict amplitude increases.

- At moderate \(d\), the earlier contribution dominates by selecting a semantic basin.
- At sufficiently large \(d\), the later contribution can overturn that commitment.
- The order effect should peak when the two contributions straddle the semantic commitment window.

A minimal bistable model illustrates the prediction. If the intervening dynamics approximately transport a semantic coordinate through

\[
g(z)=m\tanh(\kappa z),
\]

then the residual after opposing impulses is

\[
R(d)=m\tanh(\kappa d)-d.
\]

For \(m\kappa>1\), the residual changes sign at a positive critical amplitude \(d_c\).

Diffusion class-selection dynamics and the temporal dependence of guidance provide relevant foundations for this hypothesis. [Biroli et al., 2024](https://www.nature.com/articles/s41467-024-54281-3) and [Kynkäänniemi et al., 2024](https://arxiv.org/abs/2404.07724).

### 3. Competing explanations

**H1 — Nonlinear semantic commitment.** Intermediate denoising creates attracting semantic regions. The effectiveness of subsequent evidence depends on which region the trajectory previously entered.

**H2 — Time-dependent linear evidence weighting.** Different noise levels simply give evidence different effective gains. A weighted sum of likelihood contributions followed by ordinary temperature calibration explains the behavior.

### 4. Decisive discriminating intervention

Give the receiver both contradictory observations from the beginning. Exchange only their application order in two fixed guidance windows.

Define

\[
D(d)=P(\hat F=1\mid +d,-d)
-P(\hat F=1\mid -d,+d).
\]

Use paired initial noise and identical reverse trajectories up to the intervention.

A reproducible sign reversal in \(D(d)\) rejects the fixed-gain explanation, which predicts a constant ordering under any monotone output calibration. A stable ordering accurately predicted by independently estimated gains strongly deflates H1.

### 5. Cheapest counterexample / killer baseline

A scalar Bayesian log-odds decoder with two learned time-dependent gains, a prior intercept and temperature calibration.

If this predicts the complete intervention response on held-out conflict amplitudes, the proposed nonlinear commitment mechanism loses its explanatory value.

### 6. Ideal dataset and verifiable metric

**[CLEVR-CoGenT](https://cs.stanford.edu/people/jcjohns/clevr/)**, with deliberately imbalanced but nonzero frequencies of unusual color–shape combinations.

Transmit a fixed-budget semantic representation with noisy attribute evidence.

Measure:

- Rare-attribute preservation probability.
- False invention rate on corrupted common attributes.
- Critical reversal amplitude \(d_c\).
- Excess factual classification risk relative to the known Bayesian posterior.

**Research payoff:** A principled criterion for when evidence must enter a reverse process to prevent prior-induced factual erasure.

---

## B2. Can a VAR hallucination survive correction of the token that caused it?

### 1. Scientific question

Does an incorrect coarse-scale token induce finer-scale predictions that continue to reinforce the original mistake after the receiver has corrected its explicit coarse-scale representation?

### 2. Phenomenon and quantitative prediction

In a next-scale autoregressive decoder,

\[
p(r_{1:K})=\prod_{k=1}^{K}p(r_k\mid r_{<k}),
\]

an unreliable early token can influence every subsequent scale.

The unusual prediction is **persistent factual error after causal repair**.

Suppose a tentative coarse token is replaced with the receiver's common corrected estimate after it has influenced \(h\) subsequent scales. Define

\[
A(h)=
\mathbb E[
N_{\mathrm{wrong}}^{\mathrm{hard}}(h)
-
N_{\mathrm{wrong}}^{\mathrm{soft}}(h)
],
\]

where the final coarse token is identical in both reconstructions.

Predict three regimes:

- \(A(0)\approx0\).
- At intermediate uncertainty, \(A(h)\) increases with the lifetime of the tentative hard decision.
- Beyond a critical lifetime, repairing the coarse token alone recovers little factual accuracy.

The effect should be particularly strong when later scales have weak independent received evidence.

The architectural foundation is the coarse-to-fine factorization of [VAR, Tian et al., NeurIPS 2024](https://arxiv.org/abs/2404.02905).

### 3. Competing explanations

**H1 — Autoregressive self-reinforcement.** Generated descendants become internally consistent supporting evidence for an initially incorrect hypothesis.

**H2 — Ordinary representation distortion.** The coarse token directly controls reconstruction quality, and apparent propagation is explainable by the sensitivity of the multiscale VQ renderer to its input embeddings.

### 4. Decisive discriminating intervention

Use a **context-only intervention**.

At one uncertain coarse position, supply either its hard MAP embedding or the posterior-weighted embedding when generating an intermediate scale.

Then:

1. Restore the same coarse representation in both branches.
2. Allow the differing intermediate predictions to condition subsequent scales.
3. Give the final VQ renderer identical coarse and intermediate maps in both branches, preserving differences only in subsequent generated maps.

Recompute caches consistently and couple sampling randomness.

The only surviving causal path runs through generated descendants. Persistent directional errors support H1. Their disappearance supports the direct-distortion explanation.

### 5. Cheapest counterexample / killer baseline

A parallel feedforward residual predictor that estimates all missing fine-scale maps directly from the received representation, with matched or lower inference compute.

If it reproduces the same factual error growth without autoregressive feedback, recursion is unnecessary to explain the phenomenon.

### 6. Ideal dataset and verifiable metric

**[CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/)** with scene graphs, spatial relations and object-level attributes.

Measure:

- Additional wrong attributes per tentative coarse-token error.
- Errors on objects outside the initially affected region.
- Count and spatial-relation violations.
- Factual recovery as a function of correction delay \(h\).

Audit reconstructed images using a validated scene parser and blinded human adjudication of ambiguous cases.

**Research payoff:** Establish whether generative receivers require rollback of generated descendants whenever an early semantic decision is revised.

---

## B3. Can a Flow Matching receiver be perfectly calibrated on individual facts while hallucinating their combination?

### 1. Scientific question

Does independently resampling uncertain conditioning tokens during a Rectified Flow trajectory destroy joint semantic consistency even when every individual conditioning sample has the correct posterior distribution?

### 2. Phenomenon and quantitative prediction

Let an uncertain received token imply

\[
Z\mid y\sim\operatorname{Bernoulli}(q).
\]

Suppose two factual attributes \(A,B\) are determined by the same latent variable, with valid source configurations restricted to

\[
(A,B)\in\{(0,0),(1,1)\}.
\]

Consider a conditional flow

\[
\frac{dx_t}{dt}=v_\theta(x_t,t,Z_t).
\]

Compare a persistent posterior sample \(Z_t=Z\) throughout decoding with independently refreshed posterior samples across integration windows.

If the two attributes become committed in different windows, their conditioning draws may disagree.

Under idealized window-specific commitment, with correlation \(\rho\) between the two draws,

\[
\boxed{
P(\hat A\neq\hat B)=2q(1-q)(1-\rho)
}
\]

while both marginal predictions remain calibrated.

At \(q=0.5\), independent refreshing can therefore produce **50% impossible combinations despite perfect marginal calibration**.

This is a limiting-model prediction to be tested in learned velocity fields. The underlying continuous transport framework follows [Flow Matching, Lipman et al., ICLR 2023](https://arxiv.org/abs/2210.02747).

### 3. Competing explanations

**H1 — Temporally fragmented semantic commitment.** Different attributes are determined at different stages of transport, permitting incompatible posterior hypotheses to become embedded in one reconstruction.

**H2 — Ordinary conditioning noise.** The velocity field averages over the fluctuating conditioning signal, or jointly commits the attributes in the same temporal window. Generic noise magnitude explains any degradation.

### 4. Decisive discriminating intervention

Manipulate only the **temporal correlation** of posterior conditioning draws.

Construct schedules with identical per-step distributions,

\[
Z_t\sim\operatorname{Bernoulli}(q),
\]

but different persistence probabilities.

Use the same received observation, initial flow noise, integration grid, NFE and conditioning-token frequencies across the evaluation population.

Independently estimate attribute-sensitive windows on a validation set.

H1 predicts that joint violations track the correlation specifically between these windows. H2 predicts that generic fluctuation statistics or averaged conditioning suffice.

### 5. Cheapest counterexample / killer baseline

Two simple receivers provide strong challenges:

- Condition every step on the posterior-mean embedding.
- Draw one posterior hypothesis and preserve it throughout decoding.

If either matches joint factual accuracy, marginal calibration and diversity without temporal modeling, a sophisticated uncertainty mechanism is unnecessary.

### 6. Ideal dataset and verifiable metric

**[3D Shapes](https://www.tensorflow.org/datasets/catalog/shapes3d)**, using its independently labeled object shape, color, scale and background factors.

Construct a controlled source distribution linking two selected factors while retaining variation in all nuisance factors.

Measure:

- Impossible-combination probability.
- Marginal versus joint Brier scores.
- Joint posterior total variation distance.
- Conditional mutual information between reconstructed attributes.

**Research payoff:** A theory of when posterior uncertainty must remain coherent throughout generative transport, with direct implications for soft semantic decoding.

---

## B4. Why can every generated speech reconstruction agree on the wrong word?

### 1. Scientific question

Can a generative speech receiver exhibit low sampling uncertainty precisely when its learned prior confidently replaces an erased, unusual spoken word with a more familiar alternative?

### 2. Phenomenon and quantitative prediction

Let \(W\) denote the reconstructed word, \(\theta\) the generative model and \(\xi\) the sampling randomness.

For a binary lexical indicator \(U\), predictive variance decomposes as

\[
\operatorname{Var}(U\mid y)
=
\underbrace{
\mathbb E_\theta[
\operatorname{Var}_{\xi}(U\mid y,\theta)]
}_{\text{within-model variation}}
+
\underbrace{
\operatorname{Var}_\theta[
\mathbb E_{\xi}(U\mid y,\theta)]
}_{\text{between-model variation}}.
\]

A single-model sampling procedure measures only the first component.

Predict a **confidence inversion** as a phonetic erasure progressively removes distinguishing evidence:

1. Small erasures produce accurate, consistent reconstructions.
2. Intermediate erasures increase lexical disagreement.
3. Larger erasures can decrease disagreement while factual error continues increasing, as a dominant lexical prior takes over.

The further prediction is that early semantic sensitivity to model disagreement identifies some of these unanimously wrong outputs.

Generative packet-loss concealment and ensemble uncertainty provide separate foundations for this investigation. [Valin et al., 2022](https://arxiv.org/abs/2205.05785) and [Lakshminarayanan et al., 2017](https://proceedings.neurips.cc/paper_files/paper/2017/file/9ef2ed4b7fd2c810847ffa5fa85bce38-Paper.pdf).

### 3. Competing explanations

**H1 — Prior-driven lexical commitment.** A learned speech prior selects a lexical interpretation early, after which stochastic sampling predominantly changes acoustic detail.

**H2 — Conventional miscalibration.** Mask duration, received confidence, word frequency and an ordinary temperature correction explain the error. Model disagreement contributes no independent information.

### 4. Decisive discriminating intervention

At one preregistered intermediate denoising step, calculate the score difference between two independently trained speech receivers at the **same generative state**.

\[
\Delta s_t=s_{\theta_2}(x_t,y)-s_{\theta_1}(x_t,y).
\]

Compare two equal-norm perturbations:

- The actual inter-model disagreement direction.
- A randomized direction matched for energy and time-frequency support.

Both arms evaluate both models and use identical continuation noise.

Measure whether the genuine disagreement direction induces more lexical changes specifically among confidently incorrect reconstructions, after matching erasure severity and received confidence.

A positive excess supports H1. Equal effects favor generic perturbation sensitivity. A reversed effect challenges the proposed interpretation of model disagreement.

### 5. Cheapest counterexample / killer baseline

A lightweight calibrated keyword classifier operating directly on surviving speech fragments, augmented with erasure location, duration and word-frequency statistics.

If this detector dominates the generative disagreement score at equal computational budget, the proposed receiver-side uncertainty mechanism has little practical advantage.

### 6. Ideal dataset and verifiable metric

**[Google Speech Commands v2](https://arxiv.org/abs/1804.03209)** with speaker-disjoint evaluation and controlled erasure of discriminative phonetic segments.

Measure:

- Exact word substitution rate.
- Wrong-word probability conditioned on unanimous generated samples.
- Lexical Brier score and negative log-likelihood.
- Area under the selective risk–coverage curve.
- Error rate at 95% accepted coverage.

Use blinded transcription to verify generated words and count unintelligible reconstructions separately.

Ensemble disagreement remains a proxy for epistemic uncertainty. Shared model bias can defeat every ensemble member.

**Research payoff:** A factual reliability indicator for deciding when a generative speech receiver should abstain, preserve ambiguity or request additional evidence.

---

## Comparative research judgment

| Criterion | B1 | B2 | B3 | B4 |
|---|---|---|---|---|
| Fundamental scientific depth | Very high | High | Very high | High |
| Mechanism specificity | High | Very high | Very high | High |
| Analytical tractability | High | Medium | Very high | Medium |
| Experimental falsifiability | High | Very high | Very high | High |
| Direct semantic communication relevance | Very high | Very high | Very high | Very high |
| Main research risk | Guidance-schedule confounding | Residual-code incompatibility | Overly idealized factor separation | Shared ensemble bias |

### Recommended priority

**First — B3.** The strongest cleanroom research candidate. Its central prediction is analytically explicit, counterintuitive and experimentally inexpensive to falsify. It exposes a failure mode that ordinary per-token calibration can completely miss.

**Second — B2.** The strongest architecture-specific candidate. The context-only intervention provides an unusually direct way to identify whether a generative decoder manufactures supporting evidence for its own mistakes.

**Third — B1.** Potentially the deepest theoretical direction. Its value depends on demonstrating a genuine nonlinear ordering reversal that survives strong time-dependent linear baselines.

**Fourth — B4.** The strongest application-driven direction, particularly for selective reconstruction and factual safety in speech communication.

The unifying scientific opportunity is to establish **how uncertainty is transformed, propagated and sometimes concealed during generative decoding**. Each proposal isolates a different mechanism, with an independently falsifiable prediction.