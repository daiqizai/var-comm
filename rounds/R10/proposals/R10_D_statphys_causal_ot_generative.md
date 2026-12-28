# R10-D — Four cross-domain research proposals

I would prioritize mechanisms that make a **quantitative prediction before training the generative receiver**. This gives each project a viable theoretical contribution, a cheap falsification experiment, and a clear distinction from engineering improvements to existing codecs.

| Rank | Proposal | Imported mechanism | Decisive prediction | Research potential |
|---|---|---|---|---|
| 1 | **Interventional Semantic Coding** | Causal identifiability | A rate-preserving intervention separates observationally indistinguishable source and channel shifts | Very high |
| 2 | **Topological Nucleation in Generative Decoding** | Phase-field dynamics | Equal-area, equal-perimeter semantic regions disappear at different rates determined by topology | Very high |
| 3 | **Rare-Mode Extinction in Transport Decoders** | Finite-sample optimal transport | A calculable posterior-mass threshold below which a fact disappears from one-step generation | High |
| 4 | **Renormalized Semantic Tokens** | Real-space renormalization and information bottleneck | A finite number of coarse states is sufficient for exact cross-scale connectivity | High |

All four proposals use simple channels. The numerical results below are analytical calculations or exact finite-model enumerations. Neural-model experiments remain proposed experiments.

## 1. Interventional Semantic Coding — Can a receiver distinguish genuine novelty from channel corruption?

**Source discipline:** Causal inference, identifiability and statistical decision theory.  
**Generative architecture:** Conditional diffusion or VQGAN with a discrete semantic conditioning branch.

### 1. Scientific question

Can a transmitter deliberately change the statistical structure of its semantic representation, without increasing its transmission rate, so that a generative receiver can distinguish a genuine increase in rare source events from an increase in channel corruption?

The interesting setting is an unfamiliar deployment environment where both the source distribution and channel reliability may change.

There is relevant precedent in [universal denoising under channel uncertainty](https://arxiv.org/abs/cs/0504060) and [label-noise identifiability](https://proceedings.mlr.press/v202/liu23g.html). The proposed transfer is to make the semantic encoder itself an experimental intervention that resolves the ambiguity.

### 2. Phenomenon and quantitative prediction

Let \(S_i\in\{0,1\}\) indicate a source fact, such as the presence of an unusual object. Suppose

\[
S_i\sim\operatorname{Bernoulli}(p),\qquad
Y_i=S_i\oplus N_i,\qquad
N_i\sim\operatorname{Bernoulli}(q).
\]

Both \(p\) and \(q\) are unknown.

The receiver observes

\[
P(Y_i=1)=p+q-2pq.
\]

Consider two equally probable deployment environments.

| Environment | Genuine event rate \(p\) | Channel error rate \(q\) | Received positive rate | \(P(S=1\mid Y=1)\) |
|---|---:|---:|---:|---:|
| A — corruption | 0.020 | 0.125 | 0.140 | 0.125 |
| B — novelty | 0.125 | 0.020 | 0.140 | 0.875 |

The complete received sequence has the same distribution in both environments. Yet the optimal reconstruction decisions are opposite when \(Y=1\).

**Proposed intervention.** For a predetermined prefix, replace the ordinary two-bit representation with an invertible transform

\[
(S_1,S_2)\longrightarrow(S_1,S_1\oplus S_2).
\]

Both representations consume exactly two channel uses.

Write \(Z_1,Z_2\) for the corrupted transformed bits, and define

\[
a=\mathbb E[(-1)^{Z_1}],\qquad
b=\mathbb E[(-1)^{Z_2}].
\]

Under independent source samples and independent channel errors,

\[
a=(1-2p)(1-2q),\qquad
b=(1-2p)^2(1-2q).
\]

Consequently,

\[
\boxed{
p=\frac{1-b/a}{2},\qquad
q=\frac{1-a^2/b}{2}.
}
\]

The intervention makes both mechanisms identifiable for nondegenerate parameters.

**Exact numerical prediction.** I enumerated the binary model with 256 channel uses, consisting of 64 transformed pairs followed by 128 ordinary source symbols.

| Receiver | Expected per-fact error |
|---|---:|
| Passive Bayesian receiver with unknown environment | 7.25% |
| Optimized fixed pilot count and otherwise uncoded data | 3.48% |
| Interventional prefix with Bayesian joint decoding | **2.59%** |
| Environment-known ordinary transmission | 2.00% |

The pilot comparison charges lost source symbols to the reconstruction error. These figures establish a promising toy example, with stronger joint source-channel codes still to be tested.

**L2 causal contract**

- **Transmitter observes** the clean source facts and a shared encoding schedule. It does not know the deployment environment.
- **Receiver observes** noisy bits, the schedule and previously received prefix samples.
- **Decision time** comes after the prefix and before generating subsequent images.
- **Generative decision** changes the likelihood guidance attached to rare semantic tokens. The decoder either preserves the unusual fact or treats it as corruption.
- **Wrong-decision cost** is a fabricated event or a suppressed genuine event, with an explicitly specified cost ratio.
- **Visibility restriction** excludes clean test labels, actual channel quality and future source samples when decoding the suffix.

### 3. Two competing explanations

**H1 — Interventional identifiability.**  
Changing the encoder exposes statistical information about the corruption mechanism. This allows correct adaptation of the generative prior under previously unseen combinations of source and channel shift.

**H2 — Ordinary redundancy and estimation.**  
The transform is simply a small channel code whose benefit can be matched by pilot symbols, source compression followed by FEC, or conventional Bayesian joint decoding.

### 4. Decisive discriminating intervention

Change only the encoding of the prefix.

- Arm A transmits ordinary semantic bits.
- Arm B transmits the invertibly transformed semantic bits.
- Both transmit an identical suffix over an identical realization of the channel.
- Both use the same frozen generative decoder, conditioning interface, sampling steps and total bit budget.

Measure performance separately on the **unchanged suffix**.

This isolates transferable knowledge about the environment from direct error correction of the transformed symbols.

Include a negative control where the deployment environment is independently resampled between prefix and suffix. The adaptation advantage should disappear.

### 5. Cheapest counterexample / killer baseline

Start with the binary experiment without any neural network.

Compare against optimized pilot allocation, entropy coding plus short-block FEC, robust minimax decoding and an empirical Bayesian receiver using source correlations.

The most dangerous counterexample is a source whose natural correlations already identify \(q\). The intervention then offers little additional information.

**Kill criterion:** abandon the coding advantage if a conventional equal-rate code matches the suffix improvement and overall factual error across deployment shifts.

### 6. Ideal public dataset and objective metrics

**Dataset:** [CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/), using controlled scene pairs that differ in one attribute or object-presence event.

Construct environments by independently changing event prevalence and channel noise. Ensure that the remaining transmitted representation does not inadvertently reveal the event in the initial identifiability experiment.

- **Independent unit:** independently generated deployment block.
- **Ground truth:** source scene graph and intervention label.
- **Primary metrics:** rare-event false-negative rate, false-positive rate, cost-weighted factual error and environment-identification accuracy.
- **Secondary metric:** calibration of the receiver's probability that a received anomaly is genuine.

**1–2 year research depth:** extend the identifiability theorem to categorical VAR tokens, dependent sources, drifting channels and learned rate-constrained interventions.

---

## 2. Topological Nucleation — Does generative decoding erase facts according to a curvature law?

**Source discipline:** Statistical physics, nucleation theory and Allen–Cahn phase-field dynamics.  
**Generative architecture:** Discrete diffusion over VQGAN tokens or iterative masked-token generation.

### 1. Scientific question

When evidence for an object is weak, does an iterative generative receiver erase or expand that object according to a measurable interfacial curvature law?

This is motivated by the statistical-physics analysis of [dynamical regimes in diffusion models](https://www.nature.com/articles/s41467-024-54281-3), together with classical [curve-shortening dynamics](https://www.math.utoronto.ca/roberth/pde2/curve_shortening_flow.pdf).

The proposed contribution is a spatially resolved prediction of factual destruction during communication.

### 2. Phenomenon and quantitative prediction

Represent the receiver's evolving belief about foreground membership by a continuous semantic field \(m(x,t)\), with values near \(+1\) and \(-1\).

Consider the effective free energy

\[
\mathcal F[m]=
\int_\Omega
\left[
\frac{D}{2}\|\nabla m\|^2+
\frac{\lambda}{4}(m^2-1)^2-h(x)m
\right]dx.
\]

Here \(h(x)\) represents received evidence favoring one semantic state.

Gradient relaxation gives

\[
\partial_t m
=D\nabla^2m+\lambda(m-m^3)+h(x).
\]

The hypothesis is that the learned decoder approximately follows the corresponding sharp-interface dynamics over some intermediate decoding interval,

\[
v_n=v_0-D_{\mathrm{eff}}\kappa,
\]

where \(v_n\) is outward boundary velocity and \(\kappa\) is signed curvature.

For a circular object,

\[
\frac{dR}{dt}=v_0-\frac{D_{\mathrm{eff}}}{R}.
\]

This predicts a critical radius

\[
\boxed{R_c=\frac{D_{\mathrm{eff}}}{v_0}}
\]

when \(v_0>0\). Smaller objects shrink despite weak evidence supporting their existence.

#### The stronger prediction

For a planar region with area \(A\), perimeter \(P\), and Euler characteristic \(\chi\),

\[
\boxed{
\frac{dA}{dt}=v_0P-2\pi D_{\mathrm{eff}}\chi.
}
\]

The Euler characteristic equals the number of connected components minus the number of holes.

Consider two semantic configurations.

| Geometry | Area | Perimeter | Euler characteristic |
|---|---:|---:|---:|
| Two separate disks of radius \(r\) | \(2\pi r^2\) | \(4\pi r\) | 2 |
| Annulus with radii \(1.5r,0.5r\) | \(2\pi r^2\) | \(4\pi r\) | 0 |

The configurations have identical foreground area and perimeter.

Nevertheless, the predicted initial area-loss difference is

\[
\boxed{
\dot A_{\mathrm{disks}}-\dot A_{\mathrm{annulus}}
=-4\pi D_{\mathrm{eff}}.
}
\]

The difference is independent of \(r\) in the continuum regime. This is an unusually sharp signature for a learned generative decoder.

**L2 causal contract.** The transmitter sends coarse VQ tokens through an erasure channel. The receiver observes surviving tokens and the erasure mask. Before iterative refinement, it can choose whether weakly supported semantic regions should receive additional persistence. The wrong decision either destroys a real component or preserves a hallucinated component.

### 3. Two competing explanations

**H1 — Effective interfacial dynamics.**  
The generative prior creates a surface-tension-like penalty. Semantic survival depends on signed boundary curvature and topology, with parameters transferable across geometries.

**H2 — Classical smoothing or confidence thresholding.**  
The receiver merely attenuates weak features through local averaging, thresholding, or poorly calibrated token probabilities.

A particularly serious baseline is [Merriman–Bence–Osher threshold dynamics](https://www.sciencedirect.com/science/article/pii/S002199911730116X), because alternating convolution and thresholding can itself reproduce curvature motion.

### 4. Decisive discriminating intervention

Change only the topology of the initial uncertain semantic region.

1. Train a small discrete diffusion receiver on binary shapes.
2. Estimate \(v_0\) using flat interfaces and \(D_{\mathrm{eff}}\) using isolated circular regions.
3. Freeze both estimated parameters.
4. Test the matched disks and annulus example without refitting.

Match total transmitted bits, erased-token count, foreground evidence magnitude, perimeter, initial foreground area, decoder evaluations and sampling randomness.

Measure the early-time area trajectory before boundaries collide or disappear.

A successful result requires the predicted coefficient and sign to transfer to previously unseen shapes, including regions with multiple holes.

### 5. Cheapest counterexample / killer baseline

Implement four inexpensive alternatives.

- Matched Gaussian smoothing plus thresholding.
- Wiener reconstruction followed by segmentation.
- Potts-model MAP inference.
- Calibrated MBO threshold dynamics.

**Kill criterion:** reject the generative-specific contribution if a classical model calibrated on the same simple shapes predicts both intermediate trajectories and final factual errors equally well.

A stronger surviving contribution would demonstrate that channel-conditioned learned surface tension predicts failures across semantic classes and enables a useful receiver intervention.

### 6. Ideal public dataset and objective metrics

**First experiment:** procedurally generated binary shapes with exact topology.

**Public validation:** [NIST Special Database 19](https://www.nist.gov/srd/nist-special-database-19), using handwritten symbols whose distinguishing facts include loops, gaps and connected components.

- **Independent unit:** writer for handwriting evaluation, independently generated shape for synthetic evaluation.
- **Ground truth:** clean binary image and character identity.
- **Primary metrics:** exact component count, exact hole count, Euler-characteristic error and OCR accuracy.
- **Mechanism metric:** out-of-sample error of the predicted area-loss law.
- **Channel stress test:** spatially contiguous versus independently distributed erasures at the same erased fraction.

**1–2 year research depth:** derive effective interface dynamics from learned denoising scores, characterize anisotropic tension in token grids, and design topology-preserving refinement policies.

---

## 3. Rare-Mode Extinction — When does optimal transport systematically eliminate rare facts?

**Source discipline:** Optimal transport, empirical coupling theory and numerical integration.  
**Generative architecture:** Conditional flow matching or rectified flow operating on received latent representations.

### 1. Scientific question

Can finite-minibatch optimal transport cause a one-step generative receiver to completely suppress a rare source fact even when its conditional training distribution is correct?

This targets a specific limitation of fast generative communication.

Direct semantic-to-image transport already appears in [Schrödinger-bridge generative communication](https://arxiv.org/abs/2604.17802). Recent [expected minibatch OT theory](https://arxiv.org/abs/2605.12174) also analyzes batch size and integration error, including a symmetric two-atom example.

The proposed extension concerns **asymmetric posterior probabilities, communication-induced ambiguity and exact factual extinction thresholds**.

### 2. Phenomenon and quantitative prediction

Suppose the received message \(Y=y\) leaves two possible clean source states,

\[
X\mid Y=y\sim (1-p)\delta_0+p\delta_1,
\qquad p<\frac12.
\]

A conditional flow starts from a local random variable

\[
U\sim\operatorname{Uniform}(0,1).
\]

The exact monotone optimal transport map is

\[
T^*(u)=\mathbf 1\{u>1-p\}.
\]

It generates the rare source state with exactly the correct probability \(p\).

Now train using minibatch OT with batch size \(K\). Sort \(K\) random starts and match them to \(K\) independently drawn conditional endpoints.

Let \(M\sim\operatorname{Binomial}(K,p)\) denote the number of rare endpoints.

For squared-error flow matching, the population-optimal initial velocity satisfies

\[
v_0(u)=\mathbb E[X-U\mid U=u].
\]

A single Euler step therefore produces

\[
\hat X(u)=u+v_0(u)
=P(\text{assigned rare endpoint}\mid U=u).
\]

Even the largest possible starting quantile receives a rare endpoint only if the training minibatch contains one.

Thus,

\[
\sup_u\hat X(u)=1-(1-p)^K.
\]

With nearest-codeword decoding at threshold \(1/2\),

\[
\boxed{
p<1-2^{-1/K}
\quad\Longrightarrow\quad
P(\hat X_{\mathrm{hard}}=1)=0.
}
\]

For large \(K\),

\[
p_c(K)\approx\frac{\ln 2}{K}.
\]

| OT minibatch size \(K\) | Predicted extinction threshold |
|---:|---:|
| 4 | 15.91% |
| 8 | 8.30% |
| 16 | 4.24% |
| 32 | 2.14% |
| 64 | 1.08% |

A receiver with \(K=8\) can completely eliminate a fact having a true posterior probability of 7.5%.

This result applies to the specified population-regression, one-step, hard-quantization model. It does not imply that accurately integrated continuous flows must lose these modes.

#### Proposed remedy

Control the endpoint counts inside each OT coupling batch using randomized stratification,

\[
M=\lfloor Kp\rfloor+
\operatorname{Bernoulli}(Kp-\lfloor Kp\rfloor).
\]

This preserves the target marginal while reducing endpoint-count variability.

For \(Kp<1\), the new extinction threshold becomes

\[
\boxed{p_c^{\mathrm{stratified}}=\frac{1}{2K}.}
\]

At \(K=8\), this moves the threshold from 8.30% to 6.25%.

**L2 causal contract.** Training uses paired clean and corrupted samples. At inference, the receiver observes only the received representation and local randomness. Its coupling-trained velocity determines which VQ codeword is generated. The wrong-decision cost is omission of a genuine rare state or creation of a false one.

### 3. Two competing explanations

**H1 — Empirical coupling bias.**  
Random endpoint counts smooth the learned transport map. Coarse numerical integration followed by discrete decoding converts that smoothing into complete mode extinction.

**H2 — Conventional underfitting or calibration.**  
Rare facts vanish because they contribute too little to the loss or because the final threshold is miscalibrated. Ordinary class balancing, posterior calibration or stochastic rounding should solve the problem.

### 4. Decisive discriminating intervention

Change only the within-batch dependence of target samples.

- Arm A uses independent endpoint sampling.
- Arm B uses stratified endpoint counts with identical marginal frequencies.

Use the same underlying training examples, total number of presentations, architecture, optimizer, OT batch size, inference NFE, transmitted bits and received observations.

Sweep the channel-induced posterior mass \(p\) across the predicted boundary.

The strongest evidence would be an experimentally measured extinction boundary that moves from approximately \(\ln 2/K\) toward \(1/(2K)\) under the intervention.

### 5. Cheapest counterexample / killer baseline

The analytical two-state experiment requires no image model. Evaluate the expected assignment probability directly using binomial sums.

Then compare against:

- Direct categorical posterior prediction and sampling.
- Stochastic quantization of the flow endpoint.
- Class-balanced regression.
- Temperature-calibrated decoding.
- Independent-coupling flow matching at identical NFE.

**Kill criterion:** if a calibrated categorical head or stochastic rounding restores joint factual fidelity at equal compute, the practical motivation for changing the OT coupling is weak.

The deeper research opportunity is extension to correlated, high-dimensional facts where independent categorical corrections can create impossible combinations.

### 6. Ideal public dataset and objective metrics

**Dataset:** [dSprites](https://www.tensorflow.org/datasets/catalog/dsprites), whose controlled latent factors permit exact construction of ambiguous received messages.

For example, preserve shape, scale and low-order position information while erasing a bit distinguishing two spatial regions. Control the conditional frequency of the rarer region through source resampling.

- **Independent unit:** held-out latent-factor configuration.
- **Ground truth:** exact source position, shape and scale.
- **Primary metrics:** conditional rare-mode probability error, rare-event recall at fixed false-positive rate and joint attribute accuracy.
- **Mechanism metric:** measured critical posterior mass versus \(K\).
- **Distributional metric:** conditional Brier score or finite-state total variation distance.

Report posterior fidelity separately from single-image reconstruction accuracy. A well-calibrated posterior sampler can have lower per-image accuracy than MAP decoding.

**1–2 year research depth:** characterize extinction surfaces for multidimensional VQ codebooks, derive joint batch-size/NFE scaling laws, and learn condition-dependent couplings without requiring known posterior frequencies.

---

## 4. Renormalized Semantic Tokens — What information must survive extreme compression?

**Source discipline:** Real-space renormalization group, statistical mechanics of connectivity and information bottleneck.  
**Generative architecture:** Hierarchical VAR or multiscale VQGAN.

### 1. Scientific question

Can a multiscale generative communication system discover coarse tokens that retain exactly the information needed to preserve global connectivity, even when most local appearance information is discarded?

The underlying inspiration is [real-space mutual information](https://www.nature.com/articles/s41567-018-0081-4) and its [information-theoretic characterization of optimal coarse-graining](https://journals.aps.org/prx/abstract/10.1103/PhysRevX.10.011037).

The natural generative counterpart is [VAR's next-scale prediction architecture](https://arxiv.org/abs/2404.02905).

### 2. Phenomenon and quantitative prediction

Consider a binary road-network image partitioned into square tiles.

Each tile contains four designated boundary terminals, numbered cyclically. Its internal geometry may be arbitrarily complicated.

Define

\[
\Pi(X_B)=\text{partition of boundary terminals induced by internal connectivity}.
\]

Two tiles are equivalent if connecting either one to any admissible external road network always produces the same terminal-to-terminal reachability.

Formally,

\[
X_B\sim X'_B
\iff
f(X_B,E)=f(X'_B,E)
\quad\forall E,
\]

where \(E\) denotes the exterior network and \(f\) denotes reachability queries.

For planar connectivity without overpasses, the possible boundary partitions are noncrossing. Their number is the Catalan number

\[
C_n=\frac{1}{n+1}\binom{2n}{n}.
\]

For four boundary terminals,

\[
C_4=14.
\]

Therefore,

\[
\boxed{
R_{\min}=\lceil\log_2 14\rceil=4\text{ bits per tile}.
}
\]

Four bits suffice to represent every possible boundary-connectivity state, regardless of the complexity of internal pixel geometry.

Under uniform sampling of the 14 states, a deterministic three-bit representation without additional side information satisfies

\[
P(\text{exact partition recovery})
\leq \frac{8}{14}=57.14\%.
\]

A four-bit representation can reach 100%.

#### Proposed learned mechanism

Let \(Z_B\) be the coarse VAR token, \(Q\) a randomly selected global connectivity query and \(E\) the external context available at the receiver.

Train a coarse representation using

\[
\max_{p(z\mid X_B)}
I(Z_B;f_Q(X_B,E)\mid E,Q)
-\beta I(Z_B;X_B),
\]

subject to the same finite codebook budget as a conventional tokenizer.

For deterministic tiles and sufficiently rich query coverage, the minimal sufficient representation should recover the boundary-connectivity equivalence classes.

The fine-scale generative model then reconstructs plausible road geometry conditioned on these classes.

**L2 causal contract.** The transmitter sees the local tile and sends its coarse token before learning the eventual destination query. The receiver observes the transmitted tokens, surviving refinements and surrounding context. It generates missing roads subject to the inferred connectivity state. A wrong decision creates a nonexistent route or disconnects a genuine route.

### 3. Two competing explanations

**H1 — Renormalization discovers composable macroscopic variables.**  
Training on externally observable consequences produces a representation equivalent to the underlying connectivity partition. The representation transfers across tile sizes and previously unseen network compositions.

**H2 — Ordinary task-aware compression.**  
A supervised connectivity classifier, a graph codec or a conventional rate-distortion tokenizer with a connectivity penalty performs equally well. Renormalization adds no useful structure.

### 4. Decisive discriminating intervention

Change only the diversity of external connectivity queries used during coarse-token training.

- Arm A receives queries between all six pairs of boundary terminals.
- Arm B receives queries only between adjacent terminals.

Keep the training tiles, query count, four-bit vocabulary, decoder architecture, transmission rate and inference compute identical.

The four adjacent-pair answers can distinguish only **12 signatures among the 14 planar partitions**. Three different partitions share the all-disconnected-adjacent signature.

Under minimal sufficient compression and uniform state sampling, Arm B therefore has an exact-partition recovery ceiling of

\[
\frac{12}{14}=85.71\%.
\]

Arm A admits 100% recovery.

Test on unseen configurations of multiple connected tiles, with the query selected after transmission.

The predicted failure is concentrated on specific previously indistinguishable partitions, making this considerably stronger than a generic performance comparison. The ceiling for Arm B relies on actual minimal compression, which should be checked by measuring its learned representation.

### 5. Cheapest counterexample / killer baseline

Enumerate all 14 states, generate small random internal road layouts realizing each state, and train a tiny four-bit tokenizer.

The strongest baselines are:

- Exact union-find connectivity extraction and a four-bit dictionary.
- A direct supervised classifier over the 14 partitions.
- Conventional VQGAN with a connectivity auxiliary loss.
- Equal-budget unequal error protection for ordinary coarse tokens.

The exact hand-engineered codec should reach the theoretical ceiling in the idealized setting.

**Kill criterion:** if the learned representation cannot recover the equivalence classes or fails to generalize across unseen tile compositions, abandon the claim that a useful renormalization mechanism has emerged.

The learned method earns its practical value only when connectivity is uncertain, observations are noisy, or the relevant macroscopic variable is difficult to specify manually.

### 6. Ideal public dataset and objective metrics

**Dataset:** [SpaceNet 3 Road Network Detection](https://www.spacenet.ai/spacenet-roads-dataset/), with public road-centerline annotations.

Begin with controlled four-terminal tiles. Extend to variable-terminal road networks, explicitly accounting for grade-separated crossings where the planar assumption fails.

- **Independent unit:** geographically disjoint road-network region.
- **Ground truth:** annotated road graph.
- **Primary metrics:** exact boundary-partition accuracy, false-connectivity rate, false-disconnection rate and shortest-path reachability.
- **Secondary metric:** route-length distortion or APLS.
- **Mechanism metric:** conditional entropy \(H(\Pi\mid Z_B)\) and transfer to unseen compositions of tiles.

**1–2 year research depth:** develop learned recursive coarse-graining operators, characterize sufficient statistics under noisy observations, and extend the theory to continuous geometric constraints and uncertain connectivity.

---

# Comparative assessment

| Criterion | P1 — Identifiability | P2 — Nucleation | P3 — Transport | P4 — Renormalization |
|---|---|---|---|---|
| Mathematical sharpness | Excellent | Excellent | Excellent | Excellent |
| Direct relevance to communication | Excellent | High | High | Excellent |
| Distinctiveness of physical mechanism | High | Excellent | High | Excellent |
| Cheapest first test | Binary enumeration | Binary shape decoder | Binomial calculation | 14-state enumeration |
| Main classical threat | Joint source-channel coding | Threshold dynamics | Categorical sampling | Graph compression |
| Main publication risk | Existing coding theory | Effective law fails empirically | Overlap with recent OT theory | Hand-designed statistic dominates |
| Most promising architecture | Diffusion/VQGAN | Discrete diffusion | Rectified flow | VAR |

## Recommended first research sequence

**First priority — P1.** It has an exact observational impossibility result, a constructive intervention, and a measurable advantage over a simple optimized pilot baseline. The immediate research challenge is to establish when the advantage survives strong classical coding.

**Second priority — P2.** It has the most distinctive statistical-physics prediction. The matched-area, matched-perimeter topology experiment could produce a compelling scientific result even before developing a new communication algorithm.

**Third priority — P3.** It offers a particularly cheap theoretical and experimental project. Its strongest direction is the extension from single rare modes to logically dependent semantic facts, given the recent progress on finite-minibatch transport theory.

**Fourth priority — P4.** It is the strongest long-horizon direction for foundational semantic representation learning, especially if the learned coarse variables remain composable across spatial scales.

The common standard for all four projects should be that **the imported mechanism predicts a specific failure that an equally informed classical baseline either cannot explain or cannot efficiently correct**. That is the distinction that would make these research programs scientifically defensible.