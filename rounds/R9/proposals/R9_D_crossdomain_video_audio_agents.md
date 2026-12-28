# R9-D — Independent Cleanroom Divergence

Four research directions spanning neural speech, streaming video, embodied perception, and tool-using agents. Each imports a different mathematical mechanism from outside communications, with a cheap experiment designed to invalidate its central hypothesis.

The proposals are independently derived from first principles and public literature. Their novelty is a research hypothesis, without a claim of exhaustive prior-art clearance.

## Portfolio overview

| ID | Object | Imported mechanism | Central scientific bet | Cheapest test |
|---|---|---|---|---|
| D1 | Neural speech | Robust conformal prediction | Generative disagreement identifies where semantic guarantees become expensive | Frozen codec + classifier |
| D2 | Streaming video | Path-space statistical mechanics | The multiplicity of plausible missing trajectories carries identity information | CPU trajectory enumeration |
| D3 | Embodied agent | Bayesian experimental design | Delayed observations can reverse the value of currently available information | CPU gridworld |
| D4 | Tool-using agents | Program synthesis and observational equivalence | Redundancy should protect executable consequences rather than program syntax | CPU symbolic execution |

---

## D1. Can generative speech concealment certify what was actually said?

**Source discipline — Distribution-free statistics and uncertainty quantification**

### 1. Scientific question

Can disagreement among plausible reconstructions of missing speech identify commands that remain semantically certifiable under arbitrary burst placement, while keeping prediction sets small enough to execute?

### 2. Transferred mechanism and communication-induced change

Import robust conformal prediction. Ordinary calibration assumes exchangeable test examples. Packet loss introduces a second uncertainty source whose distribution can change independently of the speaker population.

Let \(x\) denote speech, \(y\) its command label, and \(m\in\mathcal M\) an admissible erasure mask. Generate \(K\) conditional reconstructions from a frozen speech prior.

Calculate

\[
\bar p_m=\frac1K\sum_k p_k,\qquad
d_m=H(\bar p_m)-\frac1K\sum_k H(p_k).
\]

Here \(d_m\) measures disagreement about command identity across reconstructions.

Define a nonconformity score

\[
s_m(y)=1-\bar p_m(y)+\lambda d_m,
\qquad
S(x,y)=\max_{m\in\mathcal M}s_m(y).
\]

Calibrate the standard split-conformal quantile \(q\) over \(S\). At reception, return

\[
C_m=\{y:s_m(y)\le q\}.
\]

Under exchangeable source examples, fixed reconstruction randomness and a specified finite mask family, this yields

\[
\Pr\{\forall m\in\mathcal M,\;Y\in C_m\}\ge 1-\alpha.
\]

The scientific challenge is **efficiency under simultaneous coverage**. Worst-case calibration can easily produce uselessly large prediction sets.

The statistical foundations come from [Conformal Risk Control](https://arxiv.org/abs/2208.02814) and [robust conformal prediction](https://arxiv.org/abs/2407.09165). Generative speech restoration provides the reconstruction mechanism through [diffusion-based speech inpainting](https://arxiv.org/abs/2508.08890).

### 3. Competing explanations

- **H1 — Reconstruction disagreement contains additional semantic information.** A confident but unstable hallucinated command can be distinguished from a genuinely recoverable command.
- **H2 — Ordinary classifier confidence suffices.** The apparent benefit comes entirely from conservative calibration, posterior averaging, or knowledge of burst duration.

### 4. Decisive discriminating intervention

Use 25 packets per one-second utterance and enumerate every contiguous three-packet erasure.

Freeze the codec, masks, classifier, reconstruction samples, transmitted bits and deadline. Compare \(\lambda=0\) against a positive \(\lambda\) selected on separate development speakers. Independently recalibrate both methods to identical 95% simultaneous coverage.

The sole intervention is whether reconstruction disagreement enters the score.

A higher correct-singleton rate supports H1. Equal efficiency or larger sets undermine it.

### 5. Cheapest counterexample / killer baseline

Calibrate a logistic predictor using posterior margin, entropy, burst position and neighboring-frame energy. Give it the same averaged posterior and robust calibration procedure.

If it matches the generative disagreement score, abandon the proposed uncertainty mechanism.

### 6. Dataset and verifiable metric

- **Dataset:** [Google Speech Commands V2](https://arxiv.org/abs/1804.03209), followed by a spoken-intent dataset.
- **Independent unit:** Speaker, initially sampling one command per speaker for simple exchangeability.
- **Primary metric:** Correct singleton execution rate at 95% simultaneous coverage.
- **Secondary metrics:** Mean prediction-set size, incorrect singleton rate and worst-mask command accuracy.

**Research depth:** Characterize the irreducible tradeoff between burst length, generative ambiguity, bitrate and attainable execution coverage. The guarantee is marginal over source examples and does not imply validity under arbitrary speaker-population shifts.

---

## D2. Does trajectory entropy preserve identity across missing video?

**Source discipline — Statistical mechanics and single-cell trajectory inference**

### 1. Scientific question

When a video burst erases an interaction between visually similar people, can the total probability mass of physically plausible missing trajectories recover identities better than the single most plausible reconstruction?

### 2. Transferred mechanism and communication-induced change

Single-cell trajectory inference reconstructs population dynamics from observations that lack individual correspondence. Relevant foundations include [Global Waddington-OT](https://arxiv.org/abs/2102.09204) and [Smooth Schrödinger Bridges](https://arxiv.org/abs/2503.00530).

A video erasure creates an analogous correspondence problem between surviving tracklets. However, the missing interval has a known duration, and identities must remain consistent across subsequent frames.

For each candidate endpoint permutation \(\pi\), define a normalized stochastic motion model over missing paths \(z_{1:L}\), including velocity continuity and learned interaction constraints.

Compare

\[
E_{\min}(\pi)=\min_z E_\theta(z,\pi)
\]

with the marginal path score

\[
F(\pi)=-\tau\log
\int \exp[-E_\theta(z,\pi)/\tau]\,dz.
\]

The second quantity incorporates the volume of plausible trajectories.

**Key possibility:** One identity assignment admits an excellent but extremely fragile trajectory. Another admits many slightly less likely trajectories whose combined probability is greater.

Burst length controls whether that distinction matters.

### 3. Competing explanations

- **H1 — Path multiplicity matters.** Missing interactions produce assignment-dependent uncertainty that cannot be recovered from the best trajectory alone.
- **H2 — Conventional motion association explains the gains.** Endpoint velocity, appearance and uncertainty-aware Hungarian matching already capture the useful information.

### 4. Decisive discriminating intervention

Extract tracklets from identical decoded video streams. Remove exactly the same 8–20-frame intervals around crossings.

Use identical frozen motion energies, candidate trajectories, endpoint observations, right-context lookahead and computation budgets.

Change only the path aggregation operator:

\[
\text{minimum energy}\quad\longleftrightarrow\quad
\text{log-sum-exp over paths}.
\]

Measure identity recovery separately for crossing and non-crossing intervals.

H1 predicts a gain concentrated in ambiguous interactions, increasing initially with gap duration. Uniform gains would suggest a generic smoothing or calibration effect.

### 5. Cheapest counterexample / killer baseline

Start with two-person crossings, two endpoint permutations and a small discrete motion model.

Use a constant-velocity Kalman predictor with full covariance and Hungarian matching.

There is also an analytical negative control. For quadratic path energies with an assignment-independent Hessian,

\[
F(\pi)=E_{\min}(\pi)+\text{constant}.
\]

Both methods must agree. Any claimed advantage in that regime indicates an implementation or sampling artifact.

### 6. Dataset and verifiable metric

- **Dataset:** [DanceTrack](https://dancetrack.github.io/), designed around similar appearance and frequent changes in relative position.
- **Independent unit:** Complete video sequence.
- **Primary metric:** Correct pre-gap to post-gap identity permutation.
- **Secondary metrics:** Identity switches per crossing, IDF1 and association accuracy after recovery.

**Research depth:** Establish when non-Gaussian motion, interactions and channel-induced temporal gaps make path entropy identifiable. A later extension could replace the analytic motion prior with a frozen video flow-matching model.

---

## D3. Can a delayed observation make the most informative packet obsolete?

**Source discipline — Bayesian experimental design and active perception**

### 1. Scientific question

Should an embodied agent request information that is currently highly uncertain, or information that will remain decision-relevant after already-transmitted observations arrive?

### 2. Transferred mechanism and communication-induced change

Bayesian experimental design selects observations that reduce uncertainty or decision error. [Equivalence-class determination](https://proceedings.neurips.cc/paper/4073-near-optimal-bayesian-active-learning-with-noisy-observations.pdf) provides a particularly relevant foundation for identifying which hypotheses require different actions.

Wireless delay introduces an additional state variable: **information already in transit**.

Let

- \(h_t\) be the receiver's available history.
- \(Y_q\) be a candidate observation requested through query \(q\).
- \(Z\) be the uncertain content of pending packets that arrive before the decision deadline.
- \(A^\star\) be the optimal action in the underlying world.

A conventional acquisition policy selects

\[
q_{\mathrm{now}}=\arg\max_q I(A^\star;Y_q\mid h_t).
\]

An arrival-aware policy instead selects

\[
q_{\mathrm{arrival}}
=\arg\max_q I(A^\star;Y_q\mid h_t,Z).
\]

The latter expectation integrates over possible pending observations and their delivery outcomes. The receiver never sees their contents prematurely.

A simple example illustrates the reversal. A pending packet will reveal the target's color. Requesting color again may be highly informative now, while requesting its location may be much more valuable at arrival.

More interestingly, complementary observations may become informative only in combination.

### 3. Competing explanations

- **H1 — Future conditional information changes the optimal acquisition policy.** Redundancy and complementarity with in-flight observations systematically reverse packet priorities.
- **H2 — Simple freshness and redundancy heuristics suffice.** Avoiding duplicate regions, prioritizing uncertainty and accounting for packet age explain essentially all gains.

### 4. Decisive discriminating intervention

Give an embodied agent four candidate observation patches, a two-bit feedback query and one fixed-size response per decision.

Generate a pending observation with a known delivery-time distribution. Use identical world beliefs, candidate patches, payload size, feedback bits, deadline and downstream planner.

Change only whether the acquisition score conditions on the predicted pending observation.

Evaluate paired worlds under identical delays and erasures. At zero pending information, the two acquisition rules should coincide.

A compelling result would show action-dependent priority reversals and improved task success, particularly when the queried and pending observations are complementary.

### 5. Cheapest counterexample / killer baseline

Enumerate small gridworlds exactly on CPU. Compare against:

- Current action-information gain.
- Spatial overlap suppression.
- Current information gain discounted by predicted delivery probability and observation redundancy.

If overlap suppression matches the proposed method even on complementary-information tasks, the expensive world-model reasoning has little justification.

### 6. Dataset and verifiable metric

- **Benchmark:** [BabyAI](https://arxiv.org/abs/1810.08272), using [GoToLocal](https://minigrid.farama.org/main/environments/babyai/GoToLocal/) and [MiniGrid Memory](https://minigrid.farama.org/v2.2.0/environments/minigrid/MemoryEnv/) with a delayed observation interface.
- **Independent unit:** Procedurally generated world and complete agent trajectory.
- **Primary metric:** Simulator-verified task completion before a fixed deadline.
- **Secondary metrics:** Excess steps, regret against a fully observed planner and successful tasks per transmitted kilobit.

**Research depth:** Extend exact belief enumeration to learned latent world models. Characterize when delay induces complementary information, redundant information or changes in which actions remain feasible.

---

## D4. Can executable consequences serve as semantic redundancy?

**Source discipline — Programming languages, formal methods and program synthesis**

### 1. Scientific question

For a lossy stream of tool calls, can a few redundant bits identifying the intended execution outcome recover correct agent behavior more efficiently than the same number of bits protecting the original call sequence?

### 2. Transferred mechanism and communication-induced change

Program synthesis uses observational equivalence to collapse programs that produce identical outputs on specified inputs. This mechanism is established in [example-directed program synthesis](https://pages.cs.wisc.edu/~aws/papers/cav13a.pdf) and [program synthesis with equivalence reduction](https://pages.cs.wisc.edu/~aws/papers/vmcai19.pdf).

Let \(P\) be a tool-call sequence, \(s\) a shared initial sandbox state, and \(T_P(s)\) its execution result.

Define a task-specific observable projection \(\phi\), including relevant state changes and required returned values.

\[
P\sim_s Q
\iff
\phi(T_P(s))=\phi(T_Q(s)).
\]

After erasure, the receiver constructs a candidate program set \(\mathcal C(r)\) using surviving calls and a frozen proposal model.

The sender transmits a \(b\)-bit label from a shared random mapping \(g_b\):

\[
u=g_b\!\left(\phi(T_P(s))\right).
\]

The receiver evaluates candidates in a sandbox, filters by the label and aggregates posterior probability over equivalent outcomes.

Communication changes the purpose of equivalence reduction. It becomes a means of allocating scarce redundancy among distinguishable consequences.

### 3. Competing explanations

- **H1 — Execution-level redundancy exploits semantic multiplicity.** Many plausible syntactic repairs collapse into relatively few distinct consequences, reducing competition between equivalent programs.
- **H2 — Conventional structured redundancy is sufficient.** Canonical serialization, constrained decoding and short syntax labels already remove most ambiguity.

### 4. Decisive discriminating intervention

Generate one fixed candidate list per corrupted tool sequence.

Provide both methods with identical surviving payloads, candidate probabilities, sandbox access, execution budgets and \(b\)-bit redundancy.

Change only the input to the shared labeling mechanism:

\[
g_b(\operatorname{canonicalize}(P))
\quad\longleftrightarrow\quad
g_b(\phi(T_P(s))).
\]

Allow both receivers to aggregate by execution outcome after filtering.

Sweep \(b\in\{2,4,8,12\}\). Stratify results by the number of distinct programs per equivalent outcome.

H1 predicts that the effect-level advantage grows with semantic multiplicity and disappears when programs have unique consequences.

### 5. Cheapest counterexample / killer baseline

Create a deterministic sandbox with file operations, shopping-list edits or calendar operations using synthetic data.

Enumerate short programs and all admissible repairs after one erased operation.

Compare against canonicalized syntax labels, grammar-constrained recovery and direct indexing of compact operation vocabularies.

If a simple canonical representation removes the advantage, the proposed mechanism is largely unnecessary.

### 6. Dataset and verifiable metric

- **Dataset:** [Berkeley Function Calling Leaderboard V3 multi-turn benchmark](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html), which supports state-based and response-based evaluation.
- **Independent unit:** Complete multi-turn session.
- **Primary metric:** Fraction of sessions satisfying all required state and response checks.
- **Secondary metrics:** Incorrect state mutation rate, ambiguity after recovery, abstention rate and redundancy bits per successful session.

**Research depth:** Investigate equivalence under partially synchronized state, nondeterministic tools and irreversible side effects. The initial experiment assumes deterministic shared sandbox state. A short label provides statistical disambiguation and cannot independently certify safe execution.

---

## Priority ranking

| Rank | Proposal | Scientific upside | Validation cost | Principal failure mode |
|---|---|---|---|---|
| **1** | **D4 — Executable consequences** | Very high | Very low | Canonical syntax already captures equivalence |
| **2** | **D3 — Pending observations** | Very high | Very low | Simple overlap suppression suffices |
| **3** | **D2 — Trajectory entropy** | High | Low | Motion uncertainty is effectively Gaussian |
| **4** | **D1 — Certified speech** | High | Low–moderate | Robust coverage produces impractically large sets |

**My recommendation is to start with D4 and D3.** Both have a falsifiable mathematical core that can be examined through exact CPU enumeration before introducing neural models. D2 is the strongest direct bridge into generative video and flow matching. D1 offers the clearest route toward a formal reliability result, with the greatest risk of a mathematically valid but practically uninformative guarantee.

Across all four directions, the initial experiments require only simple erasure or delay models. The scientific contribution rests on the structure of the source, the generative prior and the downstream decision.