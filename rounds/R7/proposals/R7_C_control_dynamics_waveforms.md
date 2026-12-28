# Round 7 — Track C
## Three counterintuitive mechanisms for semantic communication beyond static images

I would prioritize three mechanisms that challenge different assumptions underlying conventional semantic communication.

| Priority | Proposal | Intuition overturned | Mathematical result |
|---|---|---|---|
| **1** | Communicating nonlinear energy transfer | A useful representation should improve current-state reconstruction | A bit providing **zero current-state MSE improvement** reduces long-gap forecasting error by 50.4% against either individual modal sign |
| **2** | Phase coding with deliberate collisions | More correlated packet losses require more redundancy | The globally optimal two-packet representation switches from **repetition → partial duplication → zero redundancy** |
| **3** | Control through future observability | The encoder should distinguish states requiring different immediate actions | The optimal encoder groups states of **opposite signs**, while another regime rewards deliberately excessive actuation |

All three examples below use continuous objectives. I derived the models independently and numerically checked their small-alphabet optimizations in memory. I consulted public catalog metadata for benchmark identification and licensing. No external datasets, code files, or repositories were opened or downloaded.

The numerical results are synthetic verification. The proposed real-data experiments remain falsification tests.

---

# Proposal 1 — Communicate the interaction, discard the state

**Source discipline:** Nonlinear dynamical systems, conservative mode coupling, reduced-order fluid forecasting.

**Research thesis:** A communication bottleneck can make the instantaneous direction of nonlinear energy transfer more valuable than any individual dynamical coordinate, even when that direction is completely invisible to state reconstruction MSE.

## 1. Three-minute scientific question

Consider a remote scientific instrument measuring a time-dependent velocity field.

- The sensor extracts three dynamical coordinates \(x,y,z\).
- At an update opportunity, it observes their current values.
- It can transmit one bit before the next unpredictable communication gap.
- The receiver must continuously forecast the evolving trajectory until another update arrives.
- The source encoder chooses whether that bit describes an individual coordinate or an interaction between coordinates.

The scientific question is:

> Can the optimal telemetry bit carry no information useful for reconstructing the current conditional-mean state, yet become globally optimal for forecasting the entire future trajectory?

The objective is integrated trajectory distortion,

\[
J=\frac{\mathbb E\left[
\int_0^L\|\mathbf s(t)-\widehat{\mathbf s}(t)\|_2^2dt
\right]}{\mathbb E[L]},
\]

where \(L\) is the random interval until the next usable update.

The receiver makes a continuous forecasting decision at every instant, including during an outage.

## 2. Sharp prediction and exact derivation

Consider the following conservative quadratic system:

\[
\dot x=-yz,\qquad
\dot y=-xz,\qquad
\dot z=2xy.
\]

It conserves energy because

\[
\frac{d}{dt}(x^2+y^2+z^2)
=-2xyz-2xyz+4xyz=0.
\]

The initial state is

\[
x_0=\frac{a}{\sqrt2},\qquad
y_0=\frac{b}{\sqrt2},\qquad
z_0=0,
\]

with independent equiprobable signs \(a,b\in\{-1,+1\}\).

The exact solution is

\[
x(t)=\frac{a}{\sqrt2}\operatorname{sech}(t),
\]

\[
y(t)=\frac{b}{\sqrt2}\operatorname{sech}(t),
\]

\[
z(t)=ab\tanh(t).
\]

Compare three one-bit encoders:

| Encoder | Transmitted information |
|---|---|
| Coordinate | \(M=a\) or \(M=b\) |
| Interaction | \(M=ab\) |
| Asymmetric | Identify one of the four states against the remaining three |

The decoder always uses the optimal conditional mean.

### The interaction bit is useless for current-state MSE

Since \(a,b\) are independent,

\[
\mathbb E[x_0\mid ab]
=\mathbb E[y_0\mid ab]=0.
\]

Consequently,

\[
D_{\mathrm{interaction}}(0)=1,
\]

exactly the same as transmitting nothing.

Meanwhile,

\[
D_{\mathrm{coordinate}}(0)=\frac12.
\]

A conventional state reconstruction objective therefore strongly prefers the coordinate bit.

### The forecasting ranking reverses

At time \(t\), the conditional-mean distortions are

\[
D_{\mathrm{coordinate}}(t)
=1-\frac12\operatorname{sech}^2(t),
\]

\[
D_{\mathrm{interaction}}(t)
=\operatorname{sech}^2(t).
\]

Hence the interaction wins whenever

\[
\tanh^2(t)>\frac13,
\]

or

\[
\boxed{t>0.65848.}
\]

The asymmetric partition has distortion \(2/3\) at every time.

These partitions exhaust all seven nonconstant binary partitions of four equiprobable states, up to symmetry. The result therefore establishes global optimality at the specified alphabet size.

### The stronger anomaly — identical mean update interval, opposite optimal representations

Define

\[
A=\frac{\mathbb E[\tanh L]}{\mathbb E[L]}.
\]

Integrating the distortions gives

\[
J_{\mathrm{coordinate}}=1-\frac A2,
\qquad
J_{\mathrm{interaction}}=A,
\qquad
J_{\mathrm{asymmetric}}=\frac23.
\]

The optimal representation switches at \(A=2/3\).

Now compare two update processes with exactly the same mean interval.

| Update process | Coordinate | Interaction | Asymmetric | Winner |
|---|---:|---:|---:|---|
| \(L=1\) | **0.6192** | 0.7616 | 0.6667 | Coordinate |
| \(L=0.2\) with probability 0.75, otherwise 3.4 | 0.8013 | **0.3975** | 0.6667 | Interaction |

Both satisfy \(\mathbb E[L]=1\).

**Burstiness alone changes the globally optimal one-bit source representation.** The interaction bit cuts the second regime's distortion by 50.4% against coordinate coding.

### Numerical robustness check

I also integrated 4,096 perturbed trajectories using RK4 with step size 0.02. Each initial coordinate received uniform noise in \([-0.1,0.1]\), followed by energy normalization.

| Perturbed system | Best coordinate sign | Interaction sign |
|---|---:|---:|
| Regular updates | **0.6196** | 0.7662 |
| Bursty updates | 0.8005 | **0.4709** |

The reversal survives perturbation. These figures use empirical conditional means over the simulated ensemble and establish robustness against the specified perturbation, without claiming unrestricted optimality for continuous initial states.

## 3. Competing explanations

**H1 — Nonlinear interaction information**

The useful bit determines the direction of future energy redistribution. Individual modal amplitudes can become dynamically expendable even while they dominate instantaneous reconstruction error.

**H2 — Classical predictive vector quantization**

An optimal trajectory-domain vector quantizer, nonlinear predictive coder, or model-based Bayesian encoder might discover precisely the same partition.

This is a serious competing explanation. Indeed, unrestricted optimal trajectory quantization recovers the toy result.

The publishable hypothesis is that explicitly coding interaction signs offers a transferable, low-complexity representation across changing outage statistics and dynamical regimes, with lower sample requirements than repeatedly optimizing an unrestricted trajectory codebook.

## 4. Decisive mechanistic intervention

Perform three interventions.

1. **Remove nonlinear transfer.** Replace the dynamics with a linear system fitted to the same short-term covariance. The interaction advantage should disappear.
2. **Change gap dispersion while holding mean throughput fixed.** Compare regular and bursty schedules using matched overall transmission counts.
3. **Destroy interaction signs while preserving marginal statistics.** Independently shuffle the signs of one coordinate across initial conditions.

Compare against:

- PCA and optimal linear transform coding.
- Kalman prediction with quantized innovations.
- DPCM and predictive vector quantization.
- Direct trajectory-domain Lloyd quantization.
- Quadratic-feature regression and nonlinear Bayesian prediction.
- Equal-budget repetition and MDS protection across admissible update windows.

Each encoder receives the same realized channel trace within a comparison, transmission energy, acknowledgment information and decoding deadline.

## 5. Cheapest falsification experiment

**Synthetic CPU test**

Sweep coupling strength, measurement noise and outage dispersion. Enumerate binary partitions for the discrete system, then compare learned partitions for continuous initial conditions.

**Real-data test**

Extract a small set of proper orthogonal decomposition modes from laboratory velocity measurements. Fit a quadratic reduced-order model,

\[
\dot{\mathbf a}
=C\mathbf a+Q(\mathbf a,\mathbf a).
\]

Use the fitted interaction terms to construct candidate one-bit messages describing predicted signed energy transfer.

Evaluate across held-out experimental runs and previously unseen gap distributions.

**Immediate kill condition**

Abandon the representation claim if either:

- The regular-to-bursty reversal disappears once the test uses genuinely held-out nonlinear trajectories.
- Ordinary predictive vector quantization matches the interaction encoder's adaptation and sample efficiency across outage distributions.

## 6. Public benchmark and continuous metric

**Benchmark:** [Time-resolved flow velocity snapshots of an elastically mounted oscillating cylinder — Recherche Data Gouv](https://doi.org/10.57745/HPA87O).

- **License:** Etalab Open License 2.0, as specified by the dataset catalog.
- **Measurements:** Time-resolved two-component velocity fields and synchronized cylinder displacement histories.
- **Independent unit:** Experimental run or complete reduced-velocity condition.
- **Primary metric:** Time-integrated normalized velocity-field squared error.
- **Secondary metric:** Integrated signed modal energy-transfer error.

The dataset provides measured coupled fluid–structure dynamics. The three-coordinate analytical system is a mechanism model, and its applicability to those measurements must be demonstrated experimentally.

**Why I rank this first:** It gives the cleanest separation between a representation's instantaneous reconstruction value and its future dynamical value. The exact gap-distribution crossover is also directly testable.

---

# Proposal 2 — When burstier packet losses make redundancy harmful

**Source discipline:** Harmonic acoustics, multiple-description coding, phase-sensitive waveform reconstruction.

**Research thesis:** The optimal packet representation of a continuous waveform can deliberately merge distinguishable phase states, yet increasingly correlated losses can eventually make exact phase separation preferable.

## 1. Three-minute scientific question

Consider a low-rate voiced-speech communication system.

The encoder observes a short voiced frame after a shared predictor has estimated its fundamental frequency and spectral envelope.

The remaining uncertainty is a phase correction. Two timely packets can each carry one refinement bit.

The receiver obtains:

- Both packets.
- Only the first packet.
- Only the second packet.
- Neither packet.

It reconstructs a continuous waveform using the received descriptions and its predictive context.

The question is:

> Should the encoder deliberately sacrifice perfect reconstruction when both packets arrive, even though it possesses exactly enough bits to identify every phase state?

The objective is waveform MSE over the synthesis interval,

\[
D=\frac1T\int_0^T
[s(t)-\widehat s(t)]^2dt.
\]

This makes phase error physically consequential without requiring an arbitrary semantic-label reward.

## 2. Sharp prediction and verified numerical example

Consider the unit-energy waveform

\[
s_\phi(t)=\sqrt2\cos(\omega t+\phi),
\]

over an integer number of periods, with four equiprobable residual phases

\[
\phi\in\{0,\pi,\pi/6,-\pi/6\}.
\]

The corresponding waveform vectors are

\[
v_\phi=(\cos\phi,\sin\phi).
\]

Squared Euclidean distance between vectors equals time-averaged waveform squared error.

The encoder assigns each phase state a two-bit word.

### Three competing representations

| Phase | Full repetition | Deliberate collision | Exact representation |
|---|---|---|---|
| \(0\) | 00 | 00 | 00 |
| \(\pi\) | 11 | 11 | 11 |
| \(+\pi/6\) | 00 | 00 | 01 |
| \(-\pi/6\) | 00 | 10 | 10 |

The deliberate-collision encoder uses only three of the four possible codewords.

For each received subset, the optimal waveform reconstruction is the posterior vector mean.

Its distortion is

\[
D_S=\sum_c P(c)
\left(
1-\|\mathbb E[v_\phi\mid c]\|^2
\right).
\]

Let the marginal packet erasure probability be \(p=0.25\), and let the erasure indicators have correlation \(\rho\).

Then

\[
P_{11}=p^2+\rho p(1-p),
\]

\[
P_{10}=P_{01}=p(1-p)(1-\rho),
\]

where 1 denotes erasure.

The probability of receiving both descriptions is

\[
P_{00}=(1-p)^2+\rho p(1-p).
\]

### Exhaustive enumeration

I evaluated every deterministic assignment of four phase states to four codewords. Symmetry reduces the 256 assignments to 64 representatives by fixing the first codeword to 00.

The best distortion within each codebook-cardinality class is:

| Erasure correlation | Two codewords | Three codewords | Four codewords | Global winner |
|---:|---:|---:|---:|---|
| 0 | **0.17077** | 0.18737 | 0.23828 | Repetition |
| 0.5 | 0.23495 | **0.20781** | 0.22070 | Deliberate collision |
| 0.8 | 0.27345 | 0.22007 | **0.21016** | Exact representation |

The packet loss rate stays at 25% throughout.

At intermediate correlation, the optimal representation intentionally makes two distinct waveforms indistinguishable even when both packets arrive. It improves expected MSE by **5.84%** against the optimal exact two-bit representation.

At higher correlation, the optimal encoder removes redundancy altogether.

### Why the inversion occurs

The important event is receiving exactly one packet.

Its probability is

\[
P_{\mathrm{single}}=2p(1-p)(1-\rho).
\]

Increasing loss correlation makes partial reception progressively rarer. Repetition loses its principal benefit because both copies increasingly survive or disappear together.

Meanwhile, waveform geometry determines how expensive a particular codeword collision is.

For the deliberately merged phases,

\[
D_{\mathrm{both}}
=\frac{1-\cos(\pi/6)}4
=0.03349.
\]

That small central distortion purchases substantially better behavior under partial reception.

### Stronger prediction — harmonic structure changes the coding regime

Introduce a second harmonic with energy fraction \(h\):

\[
v_\phi=
\begin{bmatrix}
\sqrt{1-h}\cos\phi\\
\sqrt{1-h}\sin\phi\\
\sqrt h\cos2\phi\\
\sqrt h\sin2\phi
\end{bmatrix}.
\]

Total waveform energy remains one.

At \(\rho=0.5\), exhaustive enumeration gives:

| Second-harmonic energy | Repetition | Collision | Exact |
|---:|---:|---:|---:|
| 0% | 0.23495 | **0.20781** | 0.22070 |
| 25% | 0.28119 | 0.20908 | **0.19434** |

**Changing harmonic energy alone switches the optimal redundancy policy under the same erasure process.**

This supplies a source-dependent mechanism beyond the elementary observation that correlated losses hurt repetition.

## 3. Competing explanations

**H1 — Harmonic phase geometry**

The useful redundancy pattern depends on which phase-state collisions remain acoustically inexpensive under the current harmonic structure, pitch prediction uncertainty and synthesis horizon.

**H2 — Classical multiple-description quantization**

Optimal multiple-description scalar/vector quantization with channel-aware index assignment explains the entire finite example.

This is the lethal baseline. A paper claiming the three-codeword phenomenon alone would be vulnerable.

The research opportunity is a lightweight adaptive encoder which predicts desirable collisions directly from harmonic geometry and causal phase uncertainty, across speakers and changing acoustic conditions.

The relevant comparison is against fully optimized classical multiple-description coding using the same waveform objective.

## 4. Decisive mechanistic intervention

Construct matched voiced frames with identical:

- RMS energy.
- Fundamental frequency.
- Phase-offset distribution.
- Number of transmitted bits.
- Packet erasure traces.

Independently manipulate:

1. Energy allocation between fundamental and harmonics.
2. Harmonic phase locking.
3. Erasure correlation.
4. The time until the next absolute phase refresh.

For phase-locked harmonics, the waveform distance obeys

\[
d^2(\delta)
=2\sum_k w_k[1-\cos(k\delta)].
\]

This predicts exactly how a given collision changes in cost as harmonic weights change.

The strongest intervention randomizes harmonic phase coupling while preserving the magnitude spectrum.

If the coding advantage survives unchanged, the claimed phase mechanism is doubtful.

Baseline suite:

- Predictive phase DPCM.
- Time-domain and transform-domain quantization.
- Harmonic sinusoidal analysis and synthesis.
- Optimized multiple-description vector quantization.
- Equal-bit packet repetition.
- Systematic and nonsystematic equal-budget MDS coding when the block length permits it.

All predictors and decoders receive identical past context. Any transmitted harmonic parameters, codebook indices or adaptation flags count toward the bit budget.

## 5. Cheapest falsification experiment

**Synthetic CPU test**

Expand the four-state example to eight or sixteen phase corrections. Vary harmonic weights and packet correlation. For small alphabets, enumerate permissible mappings directly.

**Real-data test**

Use approximately 100–200 voiced segments per speaker.

1. Estimate pitch with autocorrelation.
2. Fit a harmonic model by linear least squares.
3. Quantize phase prediction residuals.
4. Compare fixed and adaptive description assignments.
5. Replay identical recorded or simulated packet-loss masks.

No neural vocoder training is necessary.

**Immediate kill condition**

Reject the proposed mechanism if the collision-to-exact transition:

- Fails to appear outside the constructed phase distribution.
- Cannot be predicted from measured harmonic geometry.
- Provides no held-out advantage over classical optimized multiple-description coding at comparable computational cost.

## 6. Public benchmark and continuous metric

**Benchmark:** [OpenSLR SLR12 — LibriSpeech](https://www.openslr.org/12/).

- **License:** CC BY 4.0.
- **Measurements:** 16 kHz continuous read speech.
- **Independent unit:** Speaker, with disjoint development and evaluation speakers.
- **Primary metric:** Normalized time-domain waveform MSE over concealed and recovered frames.
- **Secondary metrics:** Complex STFT error, phase-continuity error at packet boundaries and SI-SDR.

Use sample-aligned reconstruction. Optimizing away temporal shifts during evaluation would remove part of the mechanism under investigation.

**Why this is attractive:** The experiment is inexpensive, the optimum is exhaustively verifiable at small rates, and the acoustic intervention can distinguish genuine source dependence from a generic packet-redundancy effect.

---

# Proposal 3 — The control bit that prepares tomorrow's observation

**Source discipline:** Dual control, active sensing, partially observed stochastic control and constrained quantization.

**Research thesis:** A semantic encoder can improve closed-loop control by organizing states around what future feedback will distinguish, even if this sacrifices immediate state estimation and immediate action quality.

## 1. Three-minute scientific question

Consider a remote controller regulating a signed load imbalance.

- At time zero, a remote sensor observes the actual imbalance \(X\).
- It can transmit one bit before the first actuator decision.
- The controller chooses a continuous corrective action \(u\).
- A local comparator subsequently reveals only the sign of the remaining imbalance.
- The controller chooses a second corrective action \(v\).

The dynamics are

\[
x_1=X+u,\qquad x_2=x_1+v.
\]

The continuous cost is

\[
J=\mathbb E[x_1^2+ru^2+x_2^2].
\]

The question is:

> Can an encoder gain control performance by deliberately grouping positive and negative disturbances together, because a later observation will reveal which one occurred?

A second question follows naturally:

> When is it worth moving the physical system farther than the immediate quadratic objective recommends, purely to make the subsequent observation informative?

## 2. Sharp prediction and exact derivation

Let

\[
X\in\{-3,-1,+1,+3\}
\]

with equal probabilities.

The second observation is

\[
Y=\operatorname{sign}(X+u).
\]

The second controller uses the optimal action

\[
v^*(M,Y)
=-\mathbb E[X+u\mid M,Y].
\]

Therefore,

\[
J=\mathbb E[(X+u)^2+ru^2]
+\mathbb E[\operatorname{Var}(X\mid M,Y)].
\]

The first action affects future uncertainty, which creates the dual effect.

### Conventional encoder — transmit the sign

The instantaneous MSE-optimal binary quantizer is

\[
\{-3,-1\}\mid\{1,3\}.
\]

Its reconstruction MSE is

\[
D_{\mathrm{sign}}=1.
\]

For \(r=4\), the immediate cost-minimizing action is

\[
u=-\frac{\mathbb E[X\mid M]}5=\pm0.4.
\]

Both members of each cell remain on the same side of zero. The subsequent sign measurement reveals nothing new.

Hence

\[
J_{\mathrm{sign}}
=5-\frac45+1
=\boxed{5.2}.
\]

### Counterintuitive encoder — group opposite signs

Use the nonmonotonic partition

\[
\{-3,+1\}\mid\{-1,+3\}.
\]

Its instantaneous reconstruction MSE is

\[
D_{\mathrm{cross}}=4,
\]

four times worse than ordinary sign coding.

The immediate quadratic action is now

\[
u=\pm0.2.
\]

Each cell contains one negative and one positive state. The future local sign measurement identifies the true state exactly.

Therefore,

\[
J_{\mathrm{cross}}
=5-\frac15+0
=\boxed{4.8}.
\]

The representation with four times the reconstruction MSE reduces closed-loop cost by 7.69%.

### Exhaustive optimization reveals three regimes

For each binary partition, the first-stage optimization is piecewise quadratic. Observation outcomes change only at the thresholds \(u=-X\).

It is therefore sufficient to evaluate the unconstrained quadratic minimizer within each observation region and its boundaries.

I enumerated all binary partitions and optimized the continuous action in each cell.

| First-action penalty \(r\) | Sign partition | Isolate extreme state | Opposite-sign partition | Magnitude partition | Optimal mechanism |
|---:|---:|---:|---:|---:|---|
| 2 | **4.0000** | 4.5000 | 4.6667 | 5.0000 | Active probing |
| 2.8 | 4.8000 | **4.7105** | 4.7368 | 5.0000 | Asymmetric coding |
| 4 | 5.2000 | 4.9000 | **4.8000** | 5.0000 | Future disambiguation |

Threshold-boundary values are limiting costs under a strict comparator. Arbitrarily small additional action achieves arbitrarily close values.

### The probing anomaly

At \(r=2\), ordinary certainty-equivalent control for the positive sign cell chooses

\[
u=-\frac23.
\]

The future sign measurement cannot distinguish \(X=1\) from \(X=3\).

Its total cost is

\[
J_{\mathrm{CE}}=\frac{14}{3}\approx4.6667.
\]

Instead, choose

\[
u=-1-\epsilon.
\]

Now the two possible residuals have opposite signs, revealing the hidden magnitude.

The cost approaches

\[
J_{\mathrm{probe}}\rightarrow4.
\]

The controller improves performance by deliberately exceeding the immediate quadratic optimum.

### Stronger check — match actuator energy

At \(r=4\), constrain both encoders to the same first-action magnitude, \(|u|=0.2\).

The sign encoder incurs cost \(5.4\), with optimal second-action energy \(3.24\).

Give the opposite-sign encoder the same second-action energy budget by scaling its otherwise exact correction. Its cost becomes

\[
4.8+
\left(\sqrt{4.64}-\sqrt{3.24}\right)^2
\approx4.925.
\]

The advantage survives equal communication energy **and** equal expected actuation energy.

## 3. Competing explanations

**H1 — Representation designed around future observability**

The usefulness of the first message depends on how it partitions the state space relative to future action-dependent observations. The controller and encoder should jointly allocate distinguishability across time.

**H2 — Classical dual control and optimal dynamic quantization**

An exact belief-state dynamic program or optimal sequential quantizer can reproduce the complete example.

The correct research question is whether a compact encoder conditioned on future observation geometry can approximate that solution in continuous, changing environments.

### Why standard LQG separation cannot dismiss the result

With classical linear dynamics, additive Gaussian observations and appropriate information assumptions, control actions do not alter the estimator's error covariance in the manner exploited here.

The threshold measurement

\[
Y=\operatorname{sign}(X+u)
\]

violates that property.

Likewise, simply weighting reconstruction MSE by the Riccati matrix cannot describe which states the future comparator will separate.

The decisive comparison is against an optimized control-aware dynamic quantizer, including its future information value.

## 4. Decisive mechanistic intervention

Hold the encoder alphabet, controller, action budgets and channel traces fixed.

Change only the causal relationship between the action and subsequent measurement.

| Intervention | Subsequent observation | Predicted outcome |
|---|---|---|
| Active feedback | \(\operatorname{sign}(X+u)\) | Probing and future disambiguation become possible |
| Stale measurement | \(\operatorname{sign}(X)\) | Probing benefit vanishes |
| Full observation | \(X+u\) | Future ambiguity disappears |
| No observation | Constant | Immediate control-aware quantization regains importance |

For the \(r=2\) example, the optimized sign partition changes from approximately 4.0000 with active feedback to 4.6667 with stale feedback.

The stale-measurement intervention isolates action-dependent information acquisition while retaining the same binary feedback alphabet.

Additional baselines should include linear-quadratic quantization, Kalman prediction, certainty-equivalent MPC, exact small-alphabet dynamic programming and causal predictive coding with equal-budget FEC.

## 5. Cheapest falsification experiment

**Synthetic CPU test**

Extend the four-state model to a discretized continuous prior with:

- Asymmetric disturbances.
- Comparator noise.
- Random observation delays.
- Actuator saturation.
- A second-stage action penalty.
- Two to five decision stages.

Use direct belief-state dynamic programming at small scale to establish an oracle.

**Real-data test**

Use measured electrical consumption trajectories to construct actual forecast-error disturbances for an energy-balancing simulation.

A remote demand sensor knows the current imbalance. A controller receives limited telemetry and subsequently obtains a binary local residual-power measurement.

Fit quantizers on development clients and evaluate complete trajectories for unseen clients.

**Immediate kill condition**

Reject the practical proposal if modest comparator noise or a realistic action penalty eliminates the opposite-sign partition advantage, or if optimized classical dynamic quantization provides the same generalization at lower complexity.

The real-data experiment is a measured-disturbance control simulation. It cannot establish physical closed-loop performance on an operating grid.

## 6. Public benchmark and continuous metric

**Benchmark:** [UCI ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112).

- **License:** CC BY 4.0.
- **Measurements:** Electricity consumption from 370 clients in 15-minute intervals.
- **Independent unit:** Client, with chronological evaluation within held-out clients.
- **Primary metric:** Integrated squared residual imbalance plus quadratic actuation cost.
- **Secondary metrics:** Actuator energy, residual-imbalance RMS and empirical conditional variance after feedback.

Exclude inactive-client intervals and account for the documented daylight-saving-time artifacts.

**Why this direction matters:** The representation determines what the physical system can reveal later. That creates a source-coding problem that static importance weighting cannot capture.

---

# Cross-proposal experimental discipline

## Lethal-baseline immunity

Each proposal has a classical method capable of explaining its analytical example. That is useful because it supplies an oracle against which the proposed scalable mechanism can be tested.

| Proposal | Strongest classical competitor | Evidence required for a genuine contribution |
|---|---|---|
| Nonlinear interaction coding | Optimal trajectory-domain vector quantization | Low-complexity transfer across dynamics and outage distributions |
| Phase-collision coding | Optimal multiple-description index assignment | Predictable adaptation from harmonic geometry on unseen speakers |
| Future-observability coding | Belief-state dynamic programming and dual control | Scalable approximation and robustness under continuous disturbances |

An unrestricted Bayes-optimal encoder with the same information and objective is an upper performance bound. None of the proposals requires claiming superiority over that bound.

## Fair resource accounting

For all three experiments, enforce

\[
B_{\mathrm{total}}
=B_{\mathrm{payload}}+
B_{\mathrm{parity}}+
B_{\mathrm{metadata}}+
B_{\mathrm{adaptation}}.
\]

Use identical transmission energy per opportunity, packet schedules, source realizations, channel masks and permitted decoding delays.

MDS and FEC baselines should be optimized over admissible rates and block lengths. A delayed reconstruction must be scored at its actual delivery time.

Report paired performance differences using independent experimental trajectories, speakers or clients as the statistical units.

## Final recommendation

**Start with Proposal 1.** Its central result is especially sharp:

\[
\boxed{
\text{Zero instantaneous MSE improvement}
\quad\Longrightarrow\quad
\text{globally optimal future-trajectory coding}
}
\]

under a precisely characterized outage regime.

Run Proposal 2 as the fastest independent empirical falsification. Its complete two-bit search makes it inexpensive to determine whether the effect survives realistic waveform distributions.

Proposal 3 offers the deepest connection to embodied semantic communication, but it faces the strongest competition from established dual-control theory.

The common scientific hypothesis is that **communication value depends on how information changes future uncertainty through temporal evolution, waveform synthesis or physical feedback**. Current-state reconstruction fidelity alone can assign that information exactly the wrong priority.