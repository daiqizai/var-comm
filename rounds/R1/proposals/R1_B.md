# Task B — Generative Receiver-Side Research Ideation

I would organize the program around four distinct questions, progressing from **what errors are unavoidable**, through **why generative receivers become confidently wrong**, to **how receivers should act under channel uncertainty**.

| ID | Layer | Scientific question | Central mechanism |
|---|---|---|---|
| B1 | L1 | Does perceptual realism necessarily require factual hallucination? | Distribution matching versus posterior sampling |
| B2 | L1 | Why do generative receivers confidently contradict transmitted evidence? | Prior amplification versus evidence attenuation |
| B3 | L2 | When should a receiver distrust multiple agreeing observations? | Shared channel uncertainty and evidence dependence |
| B4 | L2 | Which uncertain semantic fact deserves the next verification bit? | Semantic dependencies and channel-dependent value of information |

These are proposed hypotheses and experiments derived from first principles. Their novelty relative to existing literature remains to be established.

---

# B1. Is factual hallucination an unavoidable price of perceptual realism? — L1

### 1. Core phenomenon and counterintuitive prediction

A generative receiver can achieve perfect distributional realism while repeatedly reconstructing the wrong semantic facts.

Consider reconstructing a street scene where the transmitted representation leaves some ambiguity about whether a pedestrian is present. A posterior-sampling diffusion decoder may occasionally generate a plausible pedestrian in an empty street or erase a real pedestrian.

**Prediction:** A substantial fraction of factual hallucinations attributed to the rate–distortion–perception tradeoff may actually arise from the receiver's sampling policy. Under certain source distributions, factual errors can be reduced substantially while maintaining exactly the same output distribution and communication rate.

### 2. Competing mechanistic explanations

- **H1 — Intrinsic perception constraint.** Matching the source distribution requires reconstructing rare semantic events at their natural frequency. Given insufficient transmitted information, this necessarily introduces factual errors.
- **H2 — Suboptimal posterior sampling.** Posterior sampling allocates rare semantic events inefficiently across observations. A receiver could preferentially reconstruct them where the transmitted evidence supports them most strongly while preserving their overall frequency.

The distinction determines whether researchers should seek more transmitted information or a better generative decision rule.

### 3. Discriminating intervention and minimal math

**Single intervention:** Change the receiver's allocation of generated semantic facts across observations, holding the encoder, rate, source distribution and output marginal distribution fixed.

Let

- \(F\in\{0,1\}\) denote a factual attribute.
- \(Y\) denote the received representation.
- \(\eta(y)=P(F=1\mid Y=y)\).
- \(q(y)=P(\hat F=1\mid Y=y)\).
- \(\pi=P(F=1)\).

Perfect marginal factual distribution matching requires

\[
\mathbb E[q(Y)]=\pi.
\]

The factual error probability is

\[
R(q)
=\mathbb E[\eta(1-q)+(1-\eta)q]
=2\pi-2\mathbb E[\eta q].
\]

Posterior sampling uses \(q(y)=\eta(y)\). Minimizing factual error under the same marginal constraint instead favors assigning positive outputs to observations with the largest posterior probabilities.

This yields an experimentally testable distinction between **posterior sampling and distribution-constrained semantic decision-making**.

For full-image distribution matching, the cleanest initial construction generates residual visual appearance from the same true class-conditional distribution under both policies.

### 4. Cheapest counterexample / falsification probe

Use a binary synthetic source with two observation types.

| Observation | Probability | \(P(F=1\mid Y)\) |
|---|---:|---:|
| Weak evidence | 0.90 | 0.01 |
| Strong evidence | 0.10 | 0.91 |

The source prevalence is exactly \(0.10\).

| Receiver | Reconstructed prevalence | Factual error |
|---|---:|---:|
| Posterior sampling | 10% | 3.42% |
| Positive only under strong evidence | 10% | 1.80% |

Both preserve the factual marginal. The second reduces factual error by approximately **47%**.

The harder falsification probe is to impose progressively richer perceptual constraints, including context-conditional distributions. If the improvement disappears immediately under meaningful conditional realism constraints, the practical scope of H2 is limited.

### 5. Ideal dataset, independent unit and metrics

**Ideal samples**

- Procedurally generated street scenes containing independently controlled pedestrians, vehicles, signs and traffic lights.
- Rare-event frequencies ranging from 1% to 50%.
- Controlled correlations between semantic facts and background context.
- Multiple compressed observations of each scene across rate budgets.

**Independent unit:** An independently generated underlying scene. Different noise realizations and generative seeds are repeated measurements.

**Ground truth:** Object existence, count, identity, position, sign content, scene structure and known generating probabilities.

**Evaluation**

- Factual insertion and deletion rates.
- Rare-event precision and recall.
- Joint semantic distribution divergence.
- Context-conditional distribution divergence.
- Factual distortion versus rate at matched perceptual quality.
- FID/KID or equivalent visual distribution metrics as secondary checks.

PSNR and LPIPS can penalize harmless texture variation while assigning relatively little importance to a small but consequential object insertion.

### 6. AI/source-side scope check

The research concerns generative sampling, semantic decision rules and distribution-constrained reconstruction. A fixed bit budget and frozen encoder suffice.

**Long-term research potential:** Develop a factual rate–distortion–perception framework that separates unavoidable ambiguity from avoidable generative decision errors.

---

# B2. Why does a generative receiver confidently contradict transmitted evidence? — L1

### 1. Core phenomenon and counterintuitive prediction

Suppose a transmitted representation contains evidence that a speed-limit sign reads 30, while the surrounding road context strongly suggests 60.

A diffusion or VAR receiver may repeatedly reconstruct 60 across independent generation seeds.

This apparent consensus can be dangerously misleading.

**Prediction:** Two receivers with identical factual accuracy and generation consistency can have fundamentally different failure mechanisms. One exaggerates contextual expectations. The other suppresses contradictory transmitted evidence. They require different corrections.

### 2. Competing mechanistic explanations

- **H1 — Prior amplification.** The generative model overweights contextual regularities learned during training. Its effective semantic prior is excessively concentrated.
- **H2 — Evidence attenuation.** The semantic information survives transmission, but the generative conditioning pathway fails to incorporate it sufficiently. The receiver underuses its available evidence.

Both mechanisms produce realistic, repeatable, confidently incorrect reconstructions.

### 3. Discriminating intervention and minimal math

**Single intervention:** Sweep the signed strength of transmitted semantic evidence while keeping the visual context and receiver fixed.

Let \(C\) denote the context and define

\[
a=\log\frac{P(F=1\mid C)}{P(F=0\mid C)}
\]

and the transmitted evidence log-likelihood ratio

\[
t=\log
\frac{p(Y\mid F=1,C)}
     {p(Y\mid F=0,C)}.
\]

An ideal Bayesian receiver satisfies

\[
\operatorname{logit}P(F=1\mid Y,C)=a+t.
\]

Approximate the generative receiver's empirical factual output distribution by

\[
\ell_\theta(t)
=\operatorname{logit}P_\theta(\hat F=1\mid Y,C)
\approx \alpha a+\beta t.
\]

The mechanisms have different signatures.

| Observable | H1 — Prior amplification | H2 — Evidence attenuation |
|---|---|---|
| Neutral evidence \(t=0\) | Excessive contextual confidence | Approximately correct |
| Sensitivity to evidence | Approximately correct | Too weak |
| Expected parameters | \(\alpha>1,\ \beta\approx1\) | \(\alpha\approx1,\ \beta<1\) |

Symmetric evidence interventions give a particularly clean diagnostic.

\[
\frac{\ell_\theta(t)+\ell_\theta(-t)}{2}
\approx\alpha a
\]

\[
\frac{\ell_\theta(t)-\ell_\theta(-t)}{2t}
\approx\beta.
\]

This separates contextual bias from evidence sensitivity without requiring access to the generator's internal probability density. Both mechanisms may coexist, and nonlinear responses would motivate a richer model.

### 4. Cheapest counterexample / falsification probe

Construct a toy visual source containing two possible digits or symbols.

- Context predicts the common symbol with probability 0.95.
- A small transmitted token supplies controlled positive or negative evidence.
- The exact Bayesian posterior is available analytically.
- Train a small conditional VQ decoder, discrete autoregressive model or diffusion model.
- Estimate factual output frequencies across generation seeds.

Sweep \(t\) from strongly contradictory to strongly supportive.

**Kill criterion:** If the receiver follows the Bayesian response curve and its error frequency matches the true posterior ambiguity, the observed hallucinations need no prior-amplification or evidence-attenuation explanation.

That outcome would itself be useful because it establishes a boundary between irreducible ambiguity and learned receiver failure.

### 5. Ideal dataset, independent unit and metrics

**Ideal samples**

A controlled visual communication benchmark with deliberately conflicting context and local evidence.

- Road type versus speed-limit digits.
- Storefront category versus actual written text.
- Vehicle appearance versus license-plate characters.
- Familiar object arrangements versus unusual but legitimate configurations.
- Multimodal context where captions and local visual details partially disagree.

Each underlying scene should support counterfactual versions differing in exactly one factual attribute.

**Independent unit:** A scene family with a distinct layout and context. Counterfactual variants remain grouped in the same split and statistical cluster.

**Ground truth:** Exact factual attributes, contextual prior probabilities, evidence likelihood ratios and resulting Bayesian posteriors.

**Evaluation**

- Estimated prior amplification and evidence sensitivity.
- High-confidence factual error rate.
- Brier score and negative log-likelihood.
- Calibration conditional on evidence strength and prior conflict.
- Frequency of unanimous but incorrect generations.
- Excess factual risk above the Bayesian oracle.

Generation diversity alone cannot distinguish intrinsic ambiguity from a shared model error. PSNR and LPIPS also miss the distinction between a correctly reconstructed symbol and a visually plausible replacement.

### 6. AI/source-side scope check

The research targets generative conditioning, prior calibration, uncertainty estimation and model architecture. It can begin entirely with controlled semantic tokens.

**Long-term research potential:** Develop evidence-calibrated generative receivers and determine which interventions should operate on the learned prior, conditioning pathway or sampling procedure.

---

# B3. When should a receiver distrust unanimous channel evidence? — L2

### 1. Core phenomenon and counterintuitive prediction

Multiple received observations agree that a rare object is present. A generative receiver interprets their agreement as overwhelming evidence and reconstructs the object confidently.

However, those observations might share a hidden channel failure.

**Prediction:** Repeated agreement can provide dramatically less information than its apparent redundancy suggests. A receiver should sometimes abstain despite receiving several mutually consistent observations with unchanged marginal error probability.

#### Communication and decision model

| Element | Specification |
|---|---|
| Transmitter | Observes the source and sends repeated or redundant evidence about a semantic fact. |
| Channel | Has an unobserved good or outage state, potentially shared across observations. |
| Receiver | Observes received symbols and a coarse indication of whether they experienced shared or independent channel conditions. |
| Timing | The reliability information is available after reception and before generative reconstruction. |
| AI decision | Determine conditioning strength, accept a reconstructed fact, or abstain and mark it unresolved. |
| Wrong-decision cost | A false factual assertion incurs unit loss. Abstention incurs a smaller explicit cost. |

The receiver does not observe the actual latent outage state.

### 2. Competing mechanistic explanations

- **H1 — Marginal reliability is sufficient.** Semantic confidence can be determined by per-observation error rates and the extent of agreement.
- **H2 — Shared latent uncertainty dominates.** Reliability depends on the joint observation likelihood. Shared channel uncertainty causes conventional evidence aggregation to become overconfident.

The broader scientific issue is whether receiver-side uncertainty should be represented independently for each token or jointly across groups of semantic tokens.

### 3. Discriminating intervention and minimal math

**Single intervention:** Change channel-state sharing across repeated observations while keeping the marginal symbol error rate, number of observations and received values fixed.

Consider five observations of a binary fact \(F\), with prior probability \(P(F=1)=0.01\).

Each channel observation has two possible states.

- Good with probability 0.8, transmitting perfectly.
- Outage with probability 0.2, producing a uniformly random bit.

The marginal error probability is 0.1.

Suppose all five received observations equal 1.

**Independent channel states**

\[
\Lambda_{\mathrm{ind}}
=\left(\frac{0.9}{0.1}\right)^5
=59049.
\]

**One shared channel state**, with independent random outputs during outage,

\[
\Lambda_{\mathrm{shared}}
=\frac{0.8+0.2(1/2)^5}{0.2(1/2)^5}
=129.
\]

Applying Bayes' rule gives

| Channel structure | Posterior probability of \(F=1\) |
|---|---:|
| Independent states | 99.83% |
| Shared state | 56.58% |

For an abstention cost of \(c=0.1\), the optimal receiver accepts a factual assertion only when

\[
\min(p,1-p)\leq c.
\]

It should confidently accept the first observation group and abstain on the second.

The received symbols and marginal error rates are identical.

### 4. Cheapest counterexample / falsification probe

The analytical binary model already disproves universal sufficiency of marginal reliability.

The cheapest learned-receiver probe is to train a small semantic decoder on mixed independent and shared-state observations.

Compare:

1. A decoder conditioned on marginal reliability.
2. The same architecture with a channel-state-sharing indicator.
3. An oracle using the exact joint likelihood.

**Kill criterion for the practical research direction:** If a simple decoder using existing observations already infers the relevant dependence and achieves near-oracle selective risk, explicit joint uncertainty modeling offers little additional benefit in that regime.

### 5. Ideal dataset, independent unit and metrics

**Ideal samples**

- Scenes containing rare, consequential facts.
- Multiple semantic tokens or redundant descriptions associated with each fact.
- Controlled grouping of tokens into transmission blocks.
- Independent variation of outage probability, group size and semantic prior.
- Matched received observations generated under different channel dependence structures.

Examples include an emergency vehicle, warning sign, restricted-access object or pedestrian entering a roadway.

**Independent unit:** An independently sampled scene and channel-state sequence. Replayed channel conditions and generation seeds are grouped by source scene.

**Ground truth:** Exact semantic facts, latent channel states, token-to-fact associations and oracle joint posteriors.

**Evaluation**

- Risk–coverage curves and area under the risk–coverage curve.
- False assertion rate at fixed coverage.
- Selective decision regret relative to the oracle.
- Group-conditional calibration error.
- High-confidence hallucination frequency versus channel correlation.
- Factual reliability as the number of redundant observations increases.

PSNR and LPIPS cannot establish whether confidence was justified or whether the receiver should have abstained.

### 6. AI/source-side scope check

The channel is a simple latent-state probability model. The contribution lies in joint uncertainty representation, evidence aggregation and selective generative reconstruction.

No channel estimation algorithm, waveform design or physical-layer optimization is required.

**Long-term research potential:** Develop generative receivers that reason about correlated evidence failures and produce calibrated uncertainty maps over reconstructed semantic facts.

---

# B4. Which semantic fact deserves the next verification bit? — L2

### 1. Core phenomenon and counterintuitive prediction

A generative receiver has reconstructed a scene with several uncertain facts. It has a limited opportunity to request additional semantic information.

A natural strategy requests verification of the most uncertain fact.

However, a moderately uncertain fact may govern several other reconstructed details. Verifying it could correct multiple hallucinations simultaneously.

**Prediction:** The optimal verification target can switch as channel quality changes, even when the initial reconstruction, semantic uncertainties and feedback budget remain identical.

#### Communication and decision model

| Element | Specification |
|---|---|
| Transmitter | Retains the source and can provide one requested binary factual answer. |
| Receiver | Observes the initial reconstruction, estimated joint semantic posterior and predicted reliability of the refinement channel. |
| Timing | The receiver chooses a query after initial decoding and before the refinement transmission. |
| Feedback | A small reliable query index identifies the requested fact. Its cost is equal across candidate queries. |
| Refinement channel | Returns one binary answer with known or estimated crossover probability \(e\). The realized error remains unknown. |
| AI decision | Select a fact for verification and determine how the answer changes the generated output. |
| Wrong-decision cost | Wasted refinement budget, remaining factual errors and possible propagation of an incorrect refinement. |

### 2. Competing mechanistic explanations

- **H1 — Local uncertainty determines verification value.** Correcting one fact primarily improves that fact. Querying the most uncertain attribute is therefore effective.
- **H2 — Joint semantic dependencies determine verification value.** Some facts carry information about several others. Their verification value depends on how reliably the refinement channel can resolve them and how strongly that evidence changes downstream decisions.

A central empirical challenge is determining whether semantic dependencies reflect real source relationships or merely correlations invented by the generator.

### 3. Discriminating intervention and minimal math

**Single intervention:** Sweep the refinement-channel error probability \(e\), holding the initial semantic posterior and candidate queries fixed.

For a receiver belief \(b\), define the optimal remaining factual risk as

\[
R(b)=\min_a\mathbb E_b[L(F,a)].
\]

The expected value of verifying fact \(i\) is

\[
V_i(e)=R(b)-
\mathbb E_{z\mid b,i,e}
\left[R(b^{i,z})\right].
\]

Here \(b^{i,z}\) denotes the updated posterior after receiving answer \(z\).

Consider a minimal example.

- Fact \(A\) has initial error probability \(0.45\) and is independent of all other facts.
- Fact \(B\) has initial error probability \(0.25\).
- Two additional facts independently agree with \(B\) with probability \(0.9\).
- The receiver may verify either \(A\) or \(B\).
- Each factual error incurs equal loss.

For a binary symmetric refinement channel, the resulting expected reductions in total factual error are

\[
V_A(e)=(0.45-e)_+,
\]

\[
V_B(e)=2.6(0.25-e)_+,
\]

where \((x)_+=\max(x,0)\).

The factor \(2.6\) includes the direct improvement to \(B\) and the improvements propagated to its two related facts.

The preference switches at

\[
e^\star=0.125.
\]

| Refinement error | Value of querying A | Value of querying B | Optimal query |
|---|---:|---:|---|
| 0% | 0.45 | 0.65 | B |
| 5% | 0.40 | 0.52 | B |
| 12.5% | 0.325 | 0.325 | Tie |
| 20% | 0.25 | 0.13 | A |
| 30% | 0.15 | 0 | A |

The most uncertain fact remains \(A\) throughout. The optimal communication decision changes solely because of refinement-channel quality.

### 4. Cheapest counterexample / falsification probe

Build an exactly enumerable four-fact probabilistic source using the dependency structure above. No image generation is initially required.

Then introduce a frozen or small learned conditional generator and measure whether verifying \(B\) actually improves the two related facts.

**Kill criterion:** If verification produces apparent changes in related attributes without improving their ground-truth accuracy, the generator's learned dependencies are unsuitable for verification planning.

This experiment also tests a potentially important failure mode in generative communication, where one noisy correction triggers several new hallucinations.

### 5. Ideal dataset, independent unit and metrics

**Ideal samples**

Construct compositional scenes with independently controllable causal and statistical dependencies.

Examples include:

- Object identity, associated components and permissible actions.
- Traffic-light state, vehicle movement and pedestrian behavior.
- Diagram labels, connecting arrows and downstream conclusions.
- Multimodal instructions containing entities, quantities and dependent steps.

Include counterfactual cases that deliberately violate common correlations so that genuine information propagation can be distinguished from stereotyped completion.

**Independent unit:** A complete underlying scene, diagram or instruction graph with a separately sampled factual configuration.

**Ground truth:** All factual attributes, dependency structure, queryable answers, refinement outcomes and task-specific error costs.

**Evaluation**

- Expected factual errors removed per transmitted bit.
- Verification-selection regret relative to an oracle.
- Downstream factual corrections per query.
- Incorrect corrections introduced per query.
- Task completion accuracy after refinement.
- Query-switching thresholds versus channel reliability.
- Performance under misspecified dependency models.

PSNR and LPIPS provide little insight into whether a refinement corrected the intended fact, repaired dependent facts or introduced consequential new errors.

### 6. AI/source-side scope check

The research concerns semantic belief modeling, active information acquisition, generative editing and decision-making under uncertainty.

A one-step verification policy with a binary refinement channel is sufficient to expose the underlying phenomenon. Complex scheduling and optimization solvers are unnecessary.

**Long-term research potential:** Develop channel-adaptive semantic verification policies that decide what information a generative receiver should request and how aggressively it should revise an existing reconstruction.

---

# Comparative assessment

| Dimension | B1 | B2 | B3 | B4 |
|---|---|---|---|---|
| Primary scientific contribution | Perception–factuality theory | Generative failure mechanisms | Joint uncertainty calibration | Adaptive semantic verification |
| Natural mathematical foundation | Constrained Bayes risk | Bayesian evidence decomposition | Latent-variable inference | Value of information |
| Channel-adaptive relevance | Indirect | Moderate | Very strong | Very strong |
| Initial computational cost | Very low | Low | Very low | Very low |
| Generative modeling depth | High | Very high | High | Very high |
| Main research risk | Gains vanish under stronger perception constraints | Prior and likelihood effects become difficult to identify | Simple channel-aware baseline suffices | Learned semantic dependencies are unreliable |
| Recommended role | Foundational theory | Core receiver science | Channel-adaptive foundation | Flagship research direction |

## Recommended 1–2 year research trajectory

I would prioritize **B2 and B4 as the two central scientific questions**, with B3 providing the channel-adaptive uncertainty foundation and B1 providing a complementary theoretical direction.

### Stage 1 — Diagnose confident hallucinations (months 1–4)

Investigate B2 using controlled contextual priors and transmitted evidence. Establish when generative confidence reflects genuine knowledge, unavoidable ambiguity or model bias.

### Stage 2 — Make uncertainty channel-aware (months 5–8)

Investigate B3 by introducing shared channel uncertainty and evaluating which receiver confidence representations support reliable selective decisions.

### Stage 3 — Turn uncertainty into communication decisions (months 9–16)

Investigate B4 using limited semantic verification. Establish when the receiver should request additional information and how channel reliability changes the optimal query.

### Stage 4 — Generalize and establish fundamental limits (months 17–24)

Extend the strongest results across diffusion, flow matching, VAR or multimodal receivers. Use B1 to examine the remaining factual errors under fixed rate and perceptual quality.

## Unifying research question

> **How should a generative semantic receiver distinguish what it knows from what it has plausibly imagined, and how should that distinction change its reconstruction and communication decisions as channel conditions vary?**

This program gives the advisor a substantive channel-adaptive research direction while keeping the researcher's primary intellectual investment in generative modeling, source statistics, uncertainty and AI decision-making.