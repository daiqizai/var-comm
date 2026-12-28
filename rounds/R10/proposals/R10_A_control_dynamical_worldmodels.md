# R10-A — Control Theory & Dynamical Systems → Streaming Embodied World Models

## Executive summary

The most promising research direction is to identify situations where **the optimal semantic message changes qualitatively because the receiver participates in the subsequent dynamics**.

I propose four distinct mechanisms. Each admits an inexpensive mathematical falsification test before investing in neural world models.

| Proposal | Imported mechanism | Surprising transmission decision | Decisive prediction |
|---|---|---|---|
| **A1. Invariant-set semantic coding** | Controlled invariance, barrier certificates | Merge perceptually distant states that admit a common safe action | Higher reconstruction error can achieve zero violations |
| **A2. Burst-sensitive latent protection** | Markov jump Lyapunov stability | Assign the unstable latent to the channel with more average losses | Stability reverses at a calculable burst-persistence threshold |
| **A3. Communicate what the robot cannot discover** | Dual control, active identification | Omit the most consequential hidden variable because the robot can probe it | Optimal message switches at a latency-dependent threshold |
| **A4. Contact-time semantic amplification** | Hybrid dynamics, saltation matrices | Protect a tiny geometric residual over a much larger pose error | Bit priority reverses as contact velocity crosses a critical value |

**Research recommendation:** A3 has the strongest conceptual upside. A4 offers the cleanest combination of nonlinear dynamics and learned representation. A2 has the strongest analytical foundation. A1 offers the fastest route to a convincing safety-oriented result.

The quantitative examples below are original toy-model derivations for this exercise. I checked the finite-state partitions and numerical stability calculations directly. The neural and robotic extensions remain research hypotheses.

---

# A1. Invariant-set semantic coding

### 1. Source mechanism and scientific question

**Source mechanism:** Controlled invariant covers, invariance entropy, and control barrier functions.

Instead of encoding which physical state the robot occupies, encode which collection of states permits a common safe control action.

> **Can a video encoder achieve a lower minimum communication rate for safe navigation by learning equivalence classes defined by shared admissible actions, even when those classes deliberately increase state reconstruction error?**

The theoretical starting points are [invariant covers for networked control](https://www.sciencedirect.com/science/article/pii/S0005109821001084) and [control barrier function theory](https://arxiv.org/abs/1609.06408).

The research opportunity is learning these partitions from uncertain visual observations and adapting them to communication delay.

### 2. Phenomenon and quantitative prediction

Let the robot obey

\[
x_{t+1}=f(x_t,u_t,w_t)
\]

with safe region \(\mathcal S=\{x:h(x)\geq0\}\).

Define the robust admissible action set

\[
\mathcal U_{\rm safe}(x)
=
\left\{u:\inf_{w\in\mathcal W}
h(f(x,u,w))\geq0\right\}.
\]

A semantic message \(m\) represents a cell \(\mathcal C_m\). Its safety condition is

\[
\boxed{
\bigcap_{x\in\mathcal C_m}
\mathcal U_{\rm safe}(x)\neq\varnothing
}
\]

For delayed packets, replace each state by its reachable uncertainty set at execution time.

This produces a fundamentally different representation objective. Two visually different scenes can share a message if they admit the same safe maneuver. Two almost identical scenes may require separate messages.

#### Exact one-bit example

Consider four equiprobable visual states corresponding to lateral offsets

\[
x\in\{-1.9,-0.2,0.2,1.9\}.
\]

The receiver chooses \(u\), and safety requires

\[
|x+u|\leq1.
\]

Only one forward bit is available.

| Coding rule | Partition | Reconstruction MSE | Best achievable violation rate |
|---|---|---:|---:|
| Optimal MSE quantizer | \(\{-1.9\},\{-0.2,0.2,1.9\}\) | 0.6217 | 25% |
| Invariant-cover quantizer | \(\{-1.9,-0.2\},\{0.2,1.9\}\) | 0.7225 | **0%** |

The symmetric MSE optimum gives the same result.

The three-state cell has diameter \(2.1\), exceeding the maximum safe diameter of \(2\). Even an optimal downstream controller must sacrifice at least one state.

The invariant partition has maximum cell diameter \(1.7\).

**Prediction:** A 16.2% increase in reconstruction MSE eliminates all violations in this example.

There is also a sharp delay-margin prediction. If uncertainty reduces the effective safety radius to \(r\), the invariant code remains feasible down to \(r=0.85\), while the MSE partition requires \(r\geq1.05\).

#### Causal contract

| Component | Specification |
|---|---|
| Sender observes | Current and past camera frames, estimated obstacle states, known channel-delay class |
| Receiver observes | Delivered message, local proprioception, known vehicle dynamics |
| Communication | \(B\) bits per decision, fixed or announced delay, zero feedback initially |
| AI decision | Which visual states share a codeword, and which geometric boundaries receive additional resolution |
| Wrong-decision cost | Collision, lane departure, or unnecessary emergency braking |

The encoder learns a conservative estimate of each codeword's feasible action intersection.

### 3. Competing explanations

**H1 — Invariant geometry determines semantic rate.**  
The important quantity is the number and geometry of robustly compatible state groups. Near safety boundaries, this can differ sharply from conventional state-space distortion.

**H2 — Ordinary task-weighted quantization is sufficient.**  
A strong state codec with uncertainty-aware decoding, distance-to-obstacle weighting, and the same barrier-function controller achieves equivalent safety.

### 4. Decisive discriminating intervention

Vary only the **effective execution-time uncertainty radius**, using a known bounded disturbance or communication delay.

Keep fixed across methods:

- Identical video inputs and frozen perception backbone.
- Exactly \(B\) forward bits and zero feedback bits.
- Identical controller and control frequency.
- Identical uncertainty information and inference budget.
- Matched episode seeds and disturbances.

Compare MSE, clearance-weighted MSE, action-imitation quantization, and invariant-cover quantization.

The decisive observable is the minimum rate

\[
B^\star(\epsilon)
=
\min\{B:\Pr(\text{violation})\leq\epsilon\}
\]

subject to a fixed minimum task-completion rate.

**H1 wins** if the feasible-rate boundary follows the predicted loss of common-action intersections and the invariant encoder lowers \(B^\star\).

**H2 wins** if a classical weighted quantizer matches that boundary.

### 5. Cheapest counterexample and killer baseline

Enumerate all seven nontrivial binary partitions of the four-state system. For every cell, solve the exact minimax safe-action problem.

Then scale to a discretized two-dimensional double integrator with obstacles.

**Killer baseline:** A directly optimized finite-state encoder/controller obtained through exhaustive search or mixed-integer programming. Also include an encoder that simply transmits the optimal safe action.

If transmitting an action label consistently matches the learned representation, the proposed representation needs a stronger justification, such as robustness across receiver-side objectives or actuator constraints.

### 6. Ideal benchmark and objective metrics

**Benchmark:** [Safety-Gymnasium](https://arxiv.org/abs/2310.12567), using vision-based navigation with hazards and a communication bottleneck inserted between perception and control.

**Independent unit:** One complete navigation episode with independently sampled geometry and initial conditions.

**Primary metrics:**

- Probability of any safety violation per episode.
- Minimum forward bits per decision at a fixed violation target.
- Goal completion within a fixed horizon.
- Emergency-stop frequency.

**Critical safeguard:** A permanently stopped robot receives a poor completion score. Safety claims from learned uncertainty sets require coverage validation before they can be treated as certificates.

---

# A2. Burst-sensitive protection of unstable world-model latents

### 1. Source mechanism and scientific question

**Source mechanism:** Mean-square Lyapunov stability of Markov jump linear systems, intermittent estimation, and anytime reliability.

> **When two communication paths have different loss correlations, should a world-model encoder assign its fastest-diverging latent to the path with worse average packet delivery because that path has shorter loss bursts?**

This builds on [Sahai and Mitter's anytime-capacity analysis](https://arxiv.org/abs/cs/0601007) and the [spectral-radius characterization of Markov jump stability](https://www.cds.caltech.edu/~murray/books/AM08/pdf/ncs-markjls_22Jan10.pdf).

The research target is discovering which learned latent directions inherit this instability and routing them accordingly.

### 2. Phenomenon and quantitative prediction

Consider two independent prediction-error modes:

\[
e_{i,t+1}=a_i 2^{-\gamma_{i,t}}e_{i,t}
\]

in an idealized zooming quantizer model, where \(\gamma=1\) represents successful one-bit refinement.

More precisely, this recursion applies to the uncertainty interval width. With a uniform conditional distribution, its squared width determines the conditional MSE.

Take

\[
a_1=1.3,\qquad a_2=1.05.
\]

Two parallel one-bit channels are available every timestep.

| Channel | Stationary erasure probability | Loss structure |
|---|---:|---|
| A | 10% | Markov burst losses |
| B | 20% | Independent losses |

Let \(q=\Pr(E_{t+1}\mid E_t)\) be burst persistence on A.

Its transition matrix in good/erased order is

\[
P_A=
\begin{bmatrix}
1-r&r\\
1-q&q
\end{bmatrix},
\qquad
r=\frac{0.1(1-q)}{0.9}.
\]

Define

\[
D=\operatorname{diag}(1/4,1).
\]

The asymptotic second-moment growth factor for mode \(i\) is

\[
\boxed{\lambda_i=a_i^2\rho(DP)}
\]

and the idealized mode is mean-square stable when \(\lambda_i<1\).

For channel B,

\[
\rho(DP_B)=0.8/4+0.2=0.4.
\]

At \(q=0.8\), channel A gives \(\rho(DP_A)\approx0.802\).

| Assignment | Fast-mode growth | Slow-mode growth | Outcome |
|---|---:|---:|---|
| Fast → A, slow → B | **1.355** | 0.441 | Unstable |
| Fast → B, slow → A | **0.676** | 0.884 | Both stable |

Thus the optimal stability assignment reverses the average-reliability ranking.

For these parameters, the fast mode assigned to A crosses its stability boundary at approximately

\[
\boxed{q^\star=0.5777.}
\]

The marginal packet-loss probability remains exactly 10% throughout this sweep.

#### Causal contract

| Component | Specification |
|---|---|
| Sender observes | Camera history, shared world-model state, previous delivery acknowledgments |
| Receiver observes | Successfully delivered latent refinements, local proprioception, past controls |
| Communication | Two forward bits per timestep, one per path, plus exactly two delayed ACK bits |
| AI decision | Which latent direction receives which path and refinement priority |
| Wrong-decision cost | Unbounded prediction uncertainty in the ideal model, or tracking failure and loss of control in the robot |

In the neural extension, estimate rollout sensitivity through the Jacobian of the closed-loop prediction-error dynamics. Learn a latent basis that exposes the unstable directions.

### 3. Competing explanations

**H1 — Multiplicative error growth determines protection.**  
Burst persistence interacts with latent expansion rates. Mean packet delivery and single-frame importance cannot generally predict the optimal assignment.

**H2 — Conventional predictive coding and link adaptation suffice.**  
The observed benefit can be explained by instantaneous error covariance, conditional loss probability, retransmission, or ordinary unequal error protection.

### 4. Decisive discriminating intervention

Sweep only \(q\), adjusting \(r\) to preserve the stationary erasure probability.

For every paired experiment, use the same:

- Two transmitted bits and two ACK bits per timestep.
- Realizations of both channel processes.
- Quantizers, predictors, controller, and available channel statistics.
- Inference budget and causal acknowledgment history.

First compare the two static assignments. Then compare:

1. Average-loss-based allocation.
2. One-step expected-MSE minimization using previous ACKs.
3. Burst-aware stability allocation.
4. An exact finite-horizon dynamic-programming scheduler for the small system.

**H1 wins** if the measured error-growth transition agrees with the predicted threshold and the stability-aware allocation improves long-horizon control over the myopic alternatives.

**H2 wins** if conditional-MSE scheduling or conventional coding removes the improvement under the same budget.

The exact dynamic-programming scheduler establishes how much of the remaining opportunity is already explained by classical optimal scheduling.

### 5. Cheapest counterexample and killer baseline

A two-dimensional CPU simulator suffices.

Propagate the two conditional second moments associated with the channel states. This avoids relying on Monte Carlo sampling of rare long bursts.

The initial experiment requires no neural network, rendered video, or physical robot.

**Killer baseline:** Exact belief-state scheduling over both channel histories and current uncertainty widths, with the same ACK history. Include budget-matched repetition or short-block protection.

The proposed neural contribution becomes weak if a fixed linear transform and a classical scheduler recover the entire improvement.

### 6. Ideal benchmark and objective metrics

**Benchmark:** [DeepMind Control Suite](https://arxiv.org/abs/1801.00690) Cartpole Balance and Swingup, followed by visually controlled flight in [Flightmare](https://arxiv.org/abs/2009.00563).

**Independent unit:** One initial-condition and channel-trace pair evaluated over a complete trajectory.

**Primary metrics:**

- Probability of remaining balanced for the full horizon.
- Time to first tracking failure.
- Tail probability of trajectory tracking error.
- Empirical second-moment growth rate in the unsaturated regime.
- Minimum rate required for a specified survival probability.

**Important limitation:** The exact threshold belongs to the idealized quantization model. Neural-model error, disturbances, finite quantizer range, and actuator saturation require separate analysis. A bounded simulator trajectory alone cannot demonstrate mean-square stability.

---

# A3. Communicate what the robot cannot discover

### 1. Source mechanism and scientific question

**Source mechanism:** Dual control, active system identification, and information-dependent control.

In dual control, a physical action can simultaneously advance the task and reveal an uncertain property of the environment.

> **Should a remote vision encoder deliberately withhold a highly consequential physical property when the receiving robot has enough time to identify it through a cheap physical probe?**

The conceptual foundations include [dual control for approximate Bayesian reinforcement learning](https://arxiv.org/abs/1510.03591) and [the dual effect in networked control scheduling](https://arxiv.org/abs/1203.0030).

The proposed transfer concerns which information must cross the communication channel when the embodied receiver can actively acquire some of it locally.

### 2. Phenomenon and quantitative prediction

Consider manipulation with two independent binary hidden variables:

- \(G\): grasp geometry or target side.
- \(M\): material or contact mode.

The remote camera can identify both. The receiver can discover \(M\) through an inexpensive tactile probe, while \(G\) remains inaccessible locally before commitment.

The encoder sends exactly one bit.

Define terminal cost

\[
L=
\mathbf1[\hat G\neq G]
+
4\mathbf1[\hat M\neq M]
+
0.2\mathbf1[\text{probe}].
\]

Let \(p\) be the probability that the packet arrives sufficiently early for a physical probe before the irreversible action deadline.

The sender knows \(p\), but does not know the realization at transmission time.

#### Strategy 1 — Send material mode

The receiver knows \(M\) and guesses \(G\).

\[
J_M=0.5.
\]

#### Strategy 2 — Send geometry

When the packet arrives early, the receiver probes and determines \(M\). Otherwise it guesses \(M\).

\[
J_G=0.2p+2(1-p).
\]

Therefore,

\[
J_G<J_M
\iff
\boxed{p>\frac56.}
\]

| Early-arrival probability | Send material \(J_M\) | Send geometry \(J_G\) | Optimal message |
|---:|---:|---:|---|
| 0.00 | 0.50 | 2.00 | Material |
| 0.50 | 0.50 | 1.10 | Material |
| 0.80 | 0.50 | 0.56 | Material |
| 0.90 | 0.50 | 0.38 | Geometry |
| 1.00 | 0.50 | 0.20 | Geometry |

I also enumerated all seven nontrivial binary partitions of the four joint states. With optimal receiver actions, no alternative partition improves on this lower envelope.

**The striking prediction:** When timely delivery is sufficiently likely, the encoder discards the property whose estimation error is four times more expensive.

The reason is its physical discoverability.

#### Causal contract

| Component | Specification |
|---|---|
| Sender observes | Remote visual evidence about geometry and contact mode, shared deadline and latency distribution |
| Receiver observes | Message on arrival, remaining time, local force and proprioceptive readings |
| Communication | One forward bit per manipulation decision, zero feedback bits |
| AI decision | Sender selects the semantic partition. Receiver selects probe, immediate commitment, and manipulation action |
| Wrong-decision cost | Incorrect grasp, slip, excessive force, wasted probe time, or deadline failure |

The robot's local measurement is generated through its own action. Its cost is explicitly included in the objective.

### 3. Competing explanations

**H1 — Semantic value depends on future embodied information acquisition.**  
The encoder should prioritize variables according to their residual decision value after the receiver's optimal probing policy.

**H2 — Static task importance or passive Bayesian uncertainty is sufficient.**  
A conventional task-aware encoder can rank variables using their estimation cost, uncertainty, and communication reliability. An independently optimized receiver can then handle probing.

### 4. Decisive discriminating intervention

Vary only the probability \(p\) of arriving before the probing deadline.

Use a two-point latency distribution with fixed early and late arrival times, both occurring before final action commitment.

Hold constant:

- Exactly one forward bit and zero feedback bits.
- Identical scene distribution and frozen visual encoder.
- Identical probe mechanism, probe cost, and tactile noise.
- Identical available receiver actions and controller compute.
- Identical knowledge of \(p\) and deadlines.

Compare a static task-aware encoder, a passive belief-based encoder, a dual-control-aware encoder, and the exact optimal decision tree.

The critical measurement is the transmitted information's identity:

\[
I(m;G),\qquad I(m;M).
\]

**H1 wins** if the representation switches its semantic content near the predicted threshold and decreases realized task cost.

**H2 wins** if the same representation remains optimal across latency regimes, or a separated encoder with an optimal probing controller recovers the full benefit.

A useful secondary falsification is to disable informative tactile sensing. The transmission reversal should disappear.

### 5. Cheapest counterexample and killer baseline

The entire binary example can be implemented through exhaustive enumeration of:

- Four physical states.
- Seven nontrivial one-bit partitions.
- Early and late arrival events.
- Probe and no-probe decisions.
- Four terminal action combinations.

For a more realistic test, introduce false tactile classifications and imperfect visual evidence.

**Killer baseline:** Exact joint communication-and-probing policy optimization as a finite-horizon partially observable decision process.

This baseline is particularly important. If a simple analytical value-of-information rule explains the neural encoder's decisions, the strongest scientific contribution would be the characterization of when communication and physical sensing substitute for each other.

### 6. Ideal benchmark and objective metrics

**Benchmark:** [robosuite](https://arxiv.org/abs/2009.12293) or [ManiSkill3](https://arxiv.org/abs/2410.00425), with a controlled manipulation extension.

Construct objects with randomized grasp geometry and friction or compliance. Give the remote visual observer evidence of both properties and restrict the receiver to local proprioception and contact measurements.

**Independent unit:** One object configuration, initialization, and communication-delay realization.

**Primary metrics:**

- Successful manipulation before deadline.
- Object slip or drop probability.
- Peak contact force.
- Probe frequency and duration.
- Total realized task cost per episode.

The specific randomized sensing arrangement is a proposed benchmark extension.

**Why this is especially promising:** It directly challenges the assumption that semantic importance is an intrinsic property of the source. Here, importance depends on what the embodied receiver can afford to learn next.

---

# A4. Contact-time semantic amplification through saltation matrices

### 1. Source mechanism and scientific question

**Source mechanism:** Saltation matrices for hybrid dynamical systems.

Contact, impact, grasp closure, and stick–slip transitions change the governing dynamics. Small errors in the estimated contact state can produce large errors in the event time and subsequent trajectory.

> **Can a streaming world-model encoder predict when a tiny contact-gap error deserves more protection than a much larger pose error by differentiating through the timing of hybrid transitions?**

The technical foundation is [Saltation Matrices: The Essential Tool for Linearizing Hybrid Dynamical Systems](https://arxiv.org/abs/2306.06862). Related work on [uncertain contact guards in hybrid Kalman filtering](https://arxiv.org/abs/2202.12729) provides a strong classical starting point.

### 2. Phenomenon and quantitative prediction

For a time-invariant switching surface \(g(x)=0\), reset map \(R\), and pre-/post-contact vector fields \(f^-,f^+\), the saltation matrix is

\[
\Xi
=
D R+
\frac{
(f^+-D Rf^-)\nabla g^\top
}{
\nabla g^\top f^-
}.
\]

The second term accounts for perturbations that change the time at which the transition occurs.

A conventional smooth rollout Jacobian can omit this contribution.

For candidate latent direction \(v_i\) with uncertainty \(\sigma_i^2\), define its predicted terminal contribution as

\[
S_i=
\sigma_i^2
\left\|
Q^{1/2}\Phi_{\rm post}
\Xi
\Phi_{\rm pre}v_i
\right\|^2.
\]

Here \(Q\) selects task-relevant terminal errors and \(\Phi\) propagates perturbations through smooth dynamics.

#### Exact contact example

An end effector approaches a moving surface with normal speed \(s\).

- Initial normal gap \(g\).
- Initial lateral offset \(b\).
- Surface tangential speed \(V\).
- Contact occurs at \(t_c=g/s\).

Once contact occurs, the surface transports the object tangentially.

At terminal time \(T>t_c\),

\[
y_T=b+V(T-g/s).
\]

Therefore,

\[
\frac{\partial y_T}{\partial g}=-\frac Vs,
\qquad
\frac{\partial y_T}{\partial b}=1.
\]

Suppose the residual uncertainties are independent equiprobable signs with magnitudes

\[
\delta_g=2\text{ mm},\qquad
\delta_b=20\text{ mm},
\qquad V=1\text{ m/s}.
\]

Each residual can be represented by one sign bit.

One bit receives guaranteed delivery. A second bit arrives before commitment with probability \(r=0.5\).

The receiver corrects the expected terminal offset using all timely bits.

The priority reversal occurs at

\[
\boxed{
s^\star=\frac{V\delta_g}{\delta_b}
=0.1\text{ m/s}.
}
\]

| Approach speed | Terminal effect of gap error | Terminal effect of lateral error | Protect first |
|---:|---:|---:|---|
| 0.05 m/s | 40 mm | 20 mm | **2 mm gap** |
| 0.10 m/s | 20 mm | 20 mm | Equal |
| 0.20 m/s | 10 mm | 20 mm | **20 mm lateral offset** |

At \(s=0.05\) m/s, protecting the smaller gap residual reduces expected terminal squared error by a factor of four.

This is a precise example of nonlinear event timing reversing the source-space error ranking.

#### Causal contract

| Component | Specification |
|---|---|
| Sender observes | Video history, estimated contact gap, approach velocity, lateral pose, predicted contact mode |
| Receiver observes | Timely residual bits, local actuator state, shared rollout model |
| Communication | Two forward bits per decision, one reliable and one deadline-limited, zero feedback |
| AI decision | Which residual receives the guaranteed-delivery position |
| Wrong-decision cost | Mistimed contact, placement error, missed grasp, collision impulse |

In the learned extension, the encoder estimates transition surfaces and post-contact dynamics from video, then allocates refinement bits using predicted hybrid sensitivity.

### 3. Competing explanations

**H1 — Hybrid transition timing creates a distinct semantic importance signal.**  
A residual becomes crucial when uncertainty along that direction shifts a consequential switching event.

**H2 — Ordinary rollout sensitivity is sufficient.**  
Smooth dynamics Jacobians, time-to-contact uncertainty, finite-difference rollout estimates, or standard controller-weighted quantization explain all useful prioritization.

### 4. Decisive discriminating intervention

Vary only normal approach speed \(s\).

Set the nominal gap to \(g=s\tau\) so that nominal time-to-contact \(\tau\) remains fixed. Keep the absolute gap and lateral uncertainty magnitudes constant.

Also match:

- Two forward bits and zero feedback bits.
- Identical channel realizations.
- Identical perception estimates.
- Identical terminal controller.
- Equal inference budgets, including sensitivity estimation.

Compare:

1. State-MSE importance.
2. Smooth rollout Jacobian importance.
3. Time-to-contact uncertainty weighting.
4. Saltation-aware importance.
5. Budget-matched finite-difference hybrid rollouts.

**H1 wins** if priority reverses near \(s^\star\), smooth prediction misses the reversal, and the saltation-based method retains an advantage on more complicated contacts under matched compute.

**H2 wins** if an inexpensive contact-time heuristic or conventional rollout method explains the entire benefit.

A particularly strong negative control is to make the pre- and post-contact tangential velocities identical. The timing-induced amplification should vanish.

### 5. Cheapest counterexample and killer baseline

The initial experiment requires only the closed-form expression for \(y_T\).

Then progress to a CPU rigid-body simulator with:

- One moving contact surface.
- A single geometric uncertainty.
- A single lateral uncertainty.
- A controllable approach speed.

**Killer baseline:** Exact hybrid rollout under each possible residual bit allocation.

A second strong baseline is the analytical time-to-contact uncertainty rule. It solves the simple example and forces the full research contribution toward multiple interacting contacts, uncertain mode sequences, or computational efficiency.

### 6. Ideal benchmark and objective metrics

**Benchmark:** [ManiSkill3](https://arxiv.org/abs/2410.00425), using pushing and precision-placement environments, with a moving-surface extension for the controlled experiment.

**Independent unit:** One complete manipulation trajectory with randomized object geometry, contact parameters, and channel realization.

**Primary metrics:**

- Final object placement error in millimeters.
- Task completion within tolerance.
- Contact-time estimation error.
- Missed-contact or unintended-contact probability.
- Peak contact impulse.
- Tail probability of large terminal pose errors.

**Technical limitation:** Near grazing contact, first-order saltation predictions can become ill-conditioned. A credible method must detect changes in contact sequence and switch to uncertainty-set propagation or explicit hybrid rollouts when linearization becomes unreliable.

---

# Cross-proposal experimental discipline

## Preventing misleading semantic-communication gains

All four projects should enforce the following common accounting protocol.

| Potential confound | Required control |
|---|---|
| Hidden forward information | Charge codebook identifiers, latent indices, allocation flags, headers, and informative silence |
| Hidden receiver feedback | Count ACKs, receiver queries, controller-state updates, and transmitted actions |
| Unequal channel knowledge | Give every compared policy the same causal channel observations and statistics |
| Unequal AI capacity | Match backbone, training data, inference compute, and controller optimization budget |
| Privileged simulation state | Use ground truth for evaluation and explicitly labeled oracle baselines only |
| Better controller masquerading as better coding | Freeze the receiver controller for representation ablations where applicable |
| Trivial safety gains | Enforce completion, progress, and deadline requirements |
| Correlated samples | Estimate uncertainty over independent episodes or trajectories, never individual video frames |

Pre-agreed deterministic allocation rules can avoid signaling overhead. Adaptive choices that the receiver cannot infer must be explicitly encoded.

Report paired episode-level performance differences with confidence intervals, alongside the complete rate–risk or rate–control frontier.

## Scientific ranking

| Criterion | A1 Invariant coding | A2 Burst stability | A3 Dual control | A4 Saltation |
|---|---|---|---|---|
| Mechanism precision | Very high | Very high | Very high | Very high |
| Conceptual originality potential | High | Moderate | **Very high** | **Very high** |
| Layer 1 representation contribution | Very high | High | Very high | Very high |
| Layer 2 decision contribution | High | Very high | Very high | High |
| CPU falsifiability | Excellent | Excellent | Excellent | Excellent |
| Classical baseline risk | High | Very high | Moderate–high | High |
| Neural research depth | High | High | Very high | Very high |

These are research judgments, not claims of established publication novelty.

## Recommended research portfolio

**Primary project — A3, embodied information acquisition.**  
Its central question is unusually consequential for semantic communication. The receiver's ability to physically investigate the world changes what the source should transmit. There is a clean one-bit threshold, an exact optimal baseline, and a natural progression toward learned multimodal manipulation.

**Second project — A4, hybrid contact dynamics.**  
This has the strongest connection to the distinctive failures of generative world models around physical interaction. It offers a mathematically interpretable mechanism for assigning extreme importance to visually subtle information.

**Analytical anchor — A2, burst-sensitive stability.**  
Use this to establish disciplined channel modeling and quantitative phase boundaries. Its principal novelty challenge is demonstrating a meaningful learned-representation contribution beyond established networked control.

**Safety-oriented project — A1, invariant semantic coding.**  
This is attractive when verifiable constraint satisfaction is the primary research objective. The crucial challenge is demonstrating an advantage over direct action transmission and classical robust quantization.

The common scientific thesis is that **semantic importance is conditional on the future evolution of the controlled system**. Safety compatibility, multiplicative instability, active physical sensing, and hybrid transition timing provide four independently testable mechanisms through which that dependence can change what gets transmitted.