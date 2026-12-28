# R30-REV — Blind adversarial review

| Candidate | Mechanism /10 | Baseline immunity /10 | Two-sided science /10 | Tractability /10 | Total /40 | Binding verdict |
|---|---:|---:|---:|---:|---:|---|
| **Blind-1** | 8 | 4 | 9 | 7 | **28** | **`ADVANCE_TO_PILOT`** |
| **Blind-6** | 7 | 3 | 7 | 3 | **20** | `DEFER_NEEDS_REDESIGN` |
| **Blind-3** | 5 | 2 | 5 | 6 | **18** | `DEFER_NEEDS_REDESIGN` |
| **Blind-4** | 4 | 2 | 5 | 4 | **15** | `DEFER_NEEDS_REDESIGN` |
| **Blind-5** | 4 | 1 | 3 | 6 | **14** | `KILL` |
| **Blind-2** | 3 | 1 | 2 | 8 | **14** | `KILL` |
| **Blind-7** | 2 | 0 | 1 | 6 | **9** | `KILL` |

**Decision: advance exactly one candidate.** Blind-1 earns a tightly bounded mechanism experiment. Its engineering justification is already severely threatened by elementary erasure coding.

I independently enumerated the algebraic examples, checked the cited literature and inspected public dataset inventories. No model training or dataset downloads were performed. No Git commands were executed and no files were modified.

---

# 1. Adversarial kill analyses

## Blind-1 — Signed forecast-error cancellation

**28/40 — `ADVANCE_TO_PILOT`**

### Collapse

The invariant input distortion is an immediate consequence of orthogonality and equal marginal inclusion probabilities. It holds even with fixed quantization error because its expected cross-term with erased residuals is pairing-independent.

The downstream claim has substantially more content, but only under a missing assumption. Define

\[
h_{ij}=F(z)-F(z-r_i-r_j)-d_i-d_j.
\]

The proposed cancellation equation omits \(h_{ij}\). It also omits the interaction with the forecaster's existing error relative to the actual future field. Both omissions matter for nonlinear dynamics.

The optimization itself is minimum-weight perfect matching on eight vertices. I confirmed exactly 105 matchings, 28 distinct edges and 15 appearances per edge.

The prior-art positioning is incomplete. [Liang and Girod](https://web.stanford.edu/~bgirod/pdfs/LiangCSVT2003.pdf) already modeled packet-loss distortion through pairwise error cross-terms. Moreover, [Transmission Factors](https://arxiv.org/abs/2610.06095) explicitly measures compression error propagated through trained PDE operators. The remaining contribution is the controlled experiment linking signed interactions to invariant-input-distortion packetization.

### Most lethal baseline

**Source-selected omission plus XOR parity.**

1. Choose the two least damaging groups to omit.
2. Pack the remaining six groups into three 64-bit packets.
3. Send their 64-bit XOR as the fourth packet.

Exactly one erasure leaves all six selected groups recoverable. Signaling the omitted pair requires 5 bits, versus 7 bits for an arbitrary matching.

For any known pair-loss objective \(D_{ij}\),

\[
\min_{i<j}D_{ij}
\leq
\min_M\frac14\sum_{(i,j)\in M}D_{ij}.
\]

This is an exact dominance result for that objective. The true future field remains unavailable to the encoder, so proxy mismatch is the only substantive escape.

I verified the parity construction across all \(105\times4\times4=1,680\) combinations of matching, selected omission and erased transmission.

### Cheapest killing experiment

Cache all single- and double-erasure forecasts on a small held-out trajectory sample. Measure whether signed cross-terms explain the actual variation across matchings and whether signed selection survives causal omission-plus-parity.

No neural training is justified.

### Data audit

[PDEBench's official Burgers inventory](https://huggingface.co/datasets/pdebench/Burgers/tree/main) lists **8.23 GB per viscosity**, hence 16.46 GB for the proposed comparison. The [original benchmark](https://arxiv.org/pdf/2210.07182) specifies 10,000 trajectories, 1,024 spatial cells and 201 stored times.

Require bounded ranged reads. Independent units are initial-condition trajectories, including grouping identical initial conditions across viscosities. These are credible scientific simulation data, with no demonstrated physical-sensor validity.

**Survival rationale:** the signed predictor can fail quantitatively despite exactly invariant input distortion. Measuring that failure would establish a useful boundary on downstream sensitivity approximations.

---

## Blind-2 — Hazard-shaped commitment

**14/40 — `KILL`**

### Collapse

This is a finite optimal-stopping exercise with a deterministic timeout representation. Before first delivery, the only new observation is elapsed failure time.

For timeout \(k\),

\[
U(k)=g\,P(T\leq k)-c\,E[\min(T,k)].
\]

Independent enumeration at \(g/c=1.9\) gives:

| Maximum wait | Channel A utility / \(c\) | Channel B utility / \(c\) |
|---|---:|---:|
| 0 | 0 | 0 |
| 1 | −0.0500 | −0.0500 |
| 2 | **+0.0833** | −0.5500 |
| 3 | −0.0833 | −0.1000 |
| 5–8 | −0.1000 | −0.1000 |

The reversal is genuine. **The quoted −0.550 is misleading as the alternative to immediate commitment.** It is B's two-slot timeout value. Its best strictly positive timeout achieves −0.050.

The broader phenomenon belongs to established [dynamic programming for monitoring anytime algorithms](https://www.cs.cmu.edu/~eugene/refs/f-thesis/Hansen-zilberstein-01.pdf).

### Most lethal baseline

A channel-indexed lookup table mapping calibrated \(g/c\) to the maximizing timeout. It receives exactly the same channel identity, local posterior, remote messages and stopping opportunities. It reproduces the optimal causal policy exactly.

If the channel identity is unavailable, both policies must infer it from identical information.

### Cheapest killing experiment

The enumeration above already kills the proposed policy contribution. Cached speech predictions can only establish how much application probability falls inside the constructed reversal region.

### Data audit

[SUPERB's keyword checkpoint](https://huggingface.co/superb/wav2vec2-base-superb-ks) uses Speech Commands v1.0. A [91 MB v0.01 test mirror](https://huggingface.co/datasets/google/speech_commands/blob/refs%2Fpr%2F5/v0.01/test-00000-of-00001.parquet) is available. Preserve speaker disjointness, the original label convention and separate gain calibration from evaluation.

Real speech cannot rescue a stopping law predetermined by a synthetic channel.

---

## Blind-3 — Perishable action chunks

**18/40 — `DEFER_NEEDS_REDESIGN`**

### Collapse

The advertised reversal is exactly separable discrete rate allocation:

\[
J(b)=\sum_{t=1}^{6}P(L\ge t)\,4^{-b_t},
\qquad \sum_t b_t=12.
\]

The marginal benefit of the next bit is

\[
\Delta_t=\frac34P(L\ge t)4^{-b_t}.
\]

Allocate each bit to the largest marginal benefit. Diminishing returns make this greedy rule globally optimal.

I enumerated all 6,188 allocations and confirmed both unique optima.

| Channel | Optimal allocation | Minimum cost | Second-best cost |
|---|---|---:|---:|
| A | 333300 | 0.062500 | 0.097656 |
| B | 222222 | 0.250000 | 0.296875 |

The entire numerical result follows from the assumed distortion curve, including the arbitrary unit penalty at zero bits.

[Quantized packetized predictive control](https://link.springer.com/article/10.1186/s13634-016-0343-1) is substantially closer prior art than the cited asynchronous chunk-execution papers. [FAST](https://arxiv.org/abs/2501.09747) also makes temporal transform coding an unavoidable comparator.

### Most lethal baseline

Survival-weighted greedy allocation with empirical coordinate distortion curves, predictive delta coding and hold-last-action on exhaustion. Include a fixed DCT allocation optimized separately for each known channel.

PushT has two action coordinates, giving 24 payload bits per chunk under the stated interpretation. Arbitrary adaptive allocation selection requires up to 13 metadata bits for 6,188 possibilities. Charge those bits unless the allocation follows a shared deterministic rule.

### Cheapest killing experiment

Replay cached demonstration chunks using actual quantization, hold-last-action and linear extrapolation. Evaluate all allocations against the greedy and DCT alternatives.

If the reversal disappears under realistic exhaustion handling, retire the numerical justification before running diffusion inference. Offline replay cannot establish closed-loop superiority.

### Data audit

The [pretrained PushT checkpoint](https://huggingface.co/lerobot/diffusion_pusht/tree/main) is approximately 1.05 GB. Its [configuration](https://huggingface.co/lerobot/diffusion_pusht/blob/main/config.json) specifies two-dimensional actions and eight execution steps. The simulator is comparatively lightweight, but repeated diffusion rollouts are expensive.

Independent units are paired initial-state episodes with common randomness. Demonstration frames are pseudoreplicates.

**Redesign requirement:** predict a contact-dependent violation of greedy optimality before running experiments. The current proposal supplies no such prediction.

---

## Blind-4 — Partial identification and generative priors

**15/40 — `DEFER_NEEDS_REDESIGN`**

### Collapse

For equally weighted opposite-label examples with identical complete observations, every deterministic classifier achieves exactly 50% paired accuracy. Randomization cannot improve the expectation.

That is elementary observational equivalence. Partial identification contributes little additional machinery.

More seriously, superior restored-token accuracy by a discriminative classifier does **not** identify prior domination. The gap can arise from reconstruction loss, sampling variance, decoding errors, representation capacity or a weak downstream shape recognizer.

The distinction between measurement-supported and prior-induced reconstruction components already has precedent in [Bhadra et al.](https://anastasio.bioengineering.illinois.edu/research/comp-imag-learn/hallucinations-recon/).

### Most lethal baseline

A token lookup classifier or regularized linear classifier on the identical masked representation, alongside direct conditional label readout from the generative model. Give all methods identical masks, color evidence and decoder compute allowances.

A single restored VQ token may already encode the shape almost perfectly.

### Cheapest killing experiment

Construct an exact observation-to-label contingency table for all three interventions, including masks, token positions and color metadata.

Compute the empirical Bayes ceiling directly. Then flip the training color prior while holding restored evidence fixed. Without a corresponding reversal in the generative decoder's residual errors, the claimed prior mechanism lacks identification.

### Data audit

[Official CLEVR-CoGenT](https://cs.stanford.edu/people/jcjohns/clevr/) is **24 GB with images**, or 106 MB without images. Its standard split changes permitted color–shape combinations. It does not automatically supply the required counterfactual pairs or 90:10 distribution.

Rendering, VQ encoding and controlled prior training are additional experimental obligations. Group every counterfactual by scene seed.

**Redesign requirement:** explicitly intervene on the learned prior and demonstrate that its effect varies with independently measured evidence strength.

---

## Blind-5 — Task-conditioned graph acquisition

**14/40 — `KILL`**

### Collapse

Let \(p\) be the posterior probability that the limited-distance route exists. The Bayes risk is

\[
R(p)=\min\{p,9(1-p)\}.
\]

The optimal decision threshold is \(0.9\). For missing edge \(e\),

\[
V(e)=R(p)-\sum_{b=0}^1P(e=b\mid y)R(p_b).
\]

Changing the OD pair changes the Boolean route function, so changing the preferred observation is an expected consequence of ordinary decision theory.

An edge's information has zero decision value whenever both conditional probabilities remain on the same side of the decision threshold.

[GPARA](https://arxiv.org/abs/2609.34172) directly threatens the frozen-prior acquisition positioning. Even earlier, [Bayesian Active Edge Evaluation](https://arxiv.org/abs/1711.07329) studied selecting uncertain graph edges for path discovery.

### Most lethal baseline

Exact posterior-weighted route-risk reduction over the same cached graph completions. One shortest-path computation per completion supplies sufficient statistics for all 16 candidate queries.

If the source knows the OD pair and complete graph, it can simply return the one-bit route decision. Otherwise, the protocol must establish how both endpoints share the missing-edge index set. Four feedback bits cannot independently address 480 edges.

### Cheapest killing experiment

Enumerate the \(2^{16}=65,536\) completions for small corrupted maps. Compute exact conditional risks under a declared posterior and count strict, positive-value OD-dependent query reversals.

A hand-coded EVSI accumulator achieves the same selection as the proposed mechanism given the same posterior. Ties and zero-value query changes contribute no evidence.

### Data audit

[SpaceNet 3](https://www.spacenet.ai/spacenet-roads-dataset/) provides separately addressable road-vector archives across four cities. Imagery downloads are unnecessary.

City-disjoint evaluation is feasible but offers only four geographic domains. Rasterizing roads onto a 16×16 lattice can introduce false junctions and destroy connectivity. OD pairs from one map are dependent observations.

**Fatal defect:** the central intervention demonstrates the definition of task-conditioned value of information.

---

## Blind-6 — Retrospective EEG refinement

**20/40 — `DEFER_NEEDS_REDESIGN`**

### Collapse

Pre-trigger recording already exists in neurological instrumentation. For example, [responsive neurostimulation systems](https://pmc.ncbi.nlm.nih.gov/articles/PMC6361057/) retain configurable pre- and post-trigger electrophysiology.

The narrower scientific question is whether delayed waveform information improves remote onset localization after accounting for everything the transmitter already knows.

Freezing the trigger schedule is necessary but insufficient. The timestamp, chosen historical second, ACK-conditioned retry behavior and selection decision can all communicate detector information.

### Most lethal baseline

At the same 128 forward bits/s, transmit a quantized posterior over candidate onset seconds, including a no-event state, with protected repetition and ACK-driven retransmission.

Give this baseline the identical causal observation window, local processing allowance, transmission schedule, burst losses, feedback and deadline.

An expensive local detector cannot be silently excluded when the proposed encoder already performs sophisticated triggering and RVQ selection.

### Cheapest killing experiment

Using cached continuous detector outputs and packet schedules, replay the deadline-constrained local posterior baseline against genuine retrospective packets, timestamp-only packets and matched sham packets.

First determine how many initially missed events even have an informative retrospective packet delivered before their deadline. If this recoverable population is negligible, further codec development is unwarranted.

### Data audit

[PhysioNet CHB-MIT](https://physionet.org/content/chbmit/1.0.0/) is open and approximately **42.6 GB**, with 198 annotated seizures in the expanded collection. The [case documentation](https://physionet.org/content/chbmit/1.0.0/chb21/) confirms the chb01/chb21 identity and recording gaps.

Patient grouping is mandatory. Reset buffers across recording discontinuities. Seizure-only EDF sampling invalidates false-alarm-rate evaluation.

Even observing zero false alarms requires approximately 30 continuous negative hours for a one-sided 95% Poisson upper bound of 0.1/hr. Reliable patient-level evaluation demands substantially more coverage.

**Redesign requirement:** establish a defensible asymmetric processing constraint and demonstrate incremental waveform value over the strongest permitted local onset posterior. The current pilot is too expensive for its unresolved identification problem.

---

## Blind-7 — Logical monotonicity and retries

**9/40 — `KILL`**

### Collapse

For one visible match:

- `ANY` is already true under every completion.
- `EXACTLY-ONE` is true precisely when the missing shard contains zero additional matches.

Consequently, only the second query can benefit from retransmission, assuming its missing result is genuinely uncertain.

A query-answer entropy policy makes the same choice. The experiment therefore fails to discriminate logical relevance from properly defined uncertainty reduction.

[CALM](https://arxiv.org/abs/1901.01930) already supplies the broader connection between monotonicity and coordination.

### Most lethal baseline

Transmit capped counts \(0,1,\geq2\), consuming two bits per shard response. Apply the symbolic stopping rule and spend the remaining budget on redundancy.

I checked 2,592 combinations of capped shard counts, erasure masks and predicates. Capping preserves both predicates exactly.

There is also a budget discrepancy:

\[
2\times4\times40+8=328\text{ bits}.
\]

The claimed 368 bits require another 40-bit response. Specify whether that response is included and how it is protected.

### Cheapest killing experiment

Enumerate the finite truth table. No LLM, database installation or API execution is necessary.

### Data audit

[AppWorld](https://arxiv.org/abs/2407.18901) is a useful interactive-agent benchmark, but artificial shard partitioning supplies the entire phenomenon here. Independent units would be account/database instances, with counterfactual predicate swaps grouped together.

**Fatal defect:** the symbolic baseline completely resolves the showcased decision. Adding an agent introduces no new mechanism.

---

# 2. Mandatory pilot contract — Blind-1 only

**Authorization is restricted to a CPU-only falsification pilot.** Passing the mechanism test establishes scientific relevance. Engineering advancement requires surviving the parity comparator as well.

## A. Registered data and fields

| Field | Frozen definition |
|---|---|
| Source | Official PDEBench Burgers, \(\nu\in\{0.001,0.1\}\) |
| Sample | First 256 trajectories per viscosity, bounded ranged reads |
| Calibration | Trajectory indices 0–63 |
| Evaluation | Indices 64–255, excluding initial conditions shared with calibration |
| Independent unit | Initial-condition vector, rounded to \(10^{-6}\), grouped across viscosities |
| Input \(x\) | Stored time index 20, spatially block-averaged from 1,024 to 64 cells |
| Target \(y\) | Stored time index 25, identically block-averaged |
| Primary regime | \(\nu=0.001\) |
| Secondary regime | \(\nu=0.1\), reported separately |
| Precision | Float64 throughout evaluation |

**Forecaster.** Freeze a periodic, first-order finite-volume Burgers solver with local Rusanov flux, centered diffusion coefficient \(\nu/\pi\), and 64 equal Euler substeps over the recorded forecast interval. This follows the [benchmark equation](https://arxiv.org/pdf/2210.07182). No learned parameters.

**Codec.** Apply an orthonormal two-level Haar transform. The 16 coarse coefficients form the protected base. Each pair of adjacent four-cell blocks supplies one residual group containing two six-bit and four five-bit detail coefficients, totaling 32 bits.

Use signed symmetric scalar quantization with nearest-even rounding and saturation. Fix the maximum absolute coefficient independently by Haar subband and viscosity using calibration data.

## B. Registered resource accounting

| Scheme | Protected coarse bits | Protected metadata | Unprotected bits | Total |
|---|---:|---:|---:|---:|
| Adaptive pairing | 121 | 7 | 256 | **384** |
| Fixed pairing | 128 | 0 | 256 | **384** |
| Adaptive omission + parity | 123 | 5 | 256 | **384** |
| Fixed omission + parity | 128 | 0 | 256 | **384** |

For 121 coarse bits, assign eight bits to the first nine coarse coefficients and seven to the remaining seven. For 123 bits, assign eight to the first eleven and seven to the remaining five. The 128-bit case uses eight each.

Also run every mechanism-control arm with the identical 121-bit base and seven-bit metadata allocation.

- One protected 128-bit block and four ordered 64-bit slots.
- Exactly one uniformly erased unprotected slot.
- Identical modulation, protection, slot duration and transmit energy per slot.
- No free side information beyond viscosity, packet positions, frozen codec parameters and the shared protocol.
- Common encoder allowance of **38 forecaster evaluations** per input, covering \(F(x)\), \(F(z)\), eight singles and 28 doubles.
- Common receiver allowance of one forecast. Use the same fixed-operation evaluation schedule across compared selectors, including parity operations and score reductions.

This is an explicitly modeled equal-energy and equal-latency experiment. Hardware energy superiority cannot be claimed from it.

## C. Registered selectors

Let \(z\) denote the complete quantized reconstruction and \(r_i\) its decoded residual groups. Resolve all ties by lexicographic ordering.

| Arm | Selection rule |
|---|---|
| Signed | Minimize \(\sum_{(i,j)\in M}d_i^\top d_j\) |
| Opposite-sign control | Maximize the same score |
| Sign-blinded | Minimize \(\sum_{(i,j)\in M}|d_i^\top d_j|\) |
| Source-energy balance | Minimize \(\sum_{(i,j)\in M}(\|r_i\|^2+\|r_j\|^2)^2\) |
| Forecast-energy balance | Replace \(r_i\) by \(d_i\) in the preceding rule |
| Random | Exact uniform average over all 105 matchings |
| Best fixed | Minimize calibration-average actual forecast MSE |
| Direct nonlinear | Minimize mean double-erasure forecast MSE relative to \(F(x)\) |
| Omission + parity | Minimize individual double-erasure forecast MSE relative to \(F(x)\), then protect the six retained groups |
| Negative control | Uniformly erase two distinct groups from all 28 possibilities, independently of selected matching |

The negative control samples without replacement. Independent Bernoulli erasures would change the erased-group-count distribution.

## D. Registered metrics

For trajectory \(a\) and matching \(M\), define

\[
I_{aM}=\frac1{256}\sum_{(i,j)\in M}
\|x_a-z_a+r_{ai}+r_{aj}\|^2,
\]

\[
R_{aM}=\frac1{256}\sum_{(i,j)\in M}
\|F(z_a-r_{ai}-r_{aj})-y_a\|^2.
\]

These are the expected per-cell input and true future-field MSE under uniform packet erasure.

Define the signed prediction

\[
S_{aM}=\frac1{128}\sum_{(i,j)\in M}d_{ai}^{\top}d_{aj}.
\]

Center \(R\) and \(S\) independently within each trajectory over all 105 matchings. Register the explanatory score

\[
Q=1-
\frac{\sum_{a,M}(\widetilde R_{aM}-\widetilde S_{aM})^2}
{\sum_{a,M}\widetilde R_{aM}^{\,2}}.
\]

No fitted slope, rescaling or post-hoc horizon selection.

For comparator \(b\), define relative improvement

\[
G_b=1-\frac{\sum_aR_{a,\mathrm{signed}}}{\sum_aR_{a,b}}.
\]

Use 2,000 paired initial-condition-cluster bootstrap replicates, seed 30802. Report one-sided 95% lower bounds using the fifth percentile. Evaluate the minimum comparator improvement jointly within each replicate.

## E. Binding stop conditions

| Stop | Mandatory rule |
|---|---|
| **S1 — Integrity** | Stop if evaluation retains fewer than 160 independent trajectories per regime, the numerical stability condition fails, any metadata is uncharged, or matching-dependent input-MSE spread exceeds \(10^{-10}\max(1,\overline I_a)\). Apply the same numerical tolerance to the negative-control matching spread. |
| **S2 — Insufficient headroom** | Stop if even the retrospective true-target oracle matching improves aggregate primary-regime MSE by less than **5%** relative to uniform random pairing. The oracle is never an operational selector. |
| **S3 — Mechanism failure** | Stop if primary-regime \(Q<0.50\), or the signed selector fails to achieve a joint bootstrap lower bound of **5% improvement** over random, sign-blinded and both energy-balanced selectors. |
| **S4 — Engineering collapse** | Stop engineering advancement if signed selection is more than **1% worse** in aggregate MSE than the best of direct nonlinear selection, full-budget fixed pairing, adaptive parity and fixed parity, or if its bootstrap lower bound against that combined comparator falls below −1%. |

A passed S3 followed by failed S4 supports a restricted scientific finding about forecast-error interactions. It provides no justification for a packetization-system superiority claim.

## F. Hard resource ceiling

| Resource | Maximum |
|---|---:|
| Total CPU | **45 core-minutes** |
| GPU | **0 minutes** |
| Data transfer | **512 MiB** |
| Working memory | **2 GiB** |
| Model training | **None** |
| Evaluation trajectories | **384 before duplicate exclusions**, across both regimes |

The transfer allowance assumes functioning ranged access to the required trajectory slices. If that access fails within the cap, terminate the pilot for data-access failure. Do not silently substitute a differently downsampled mirror or download the full archives.

---

## Final disposition

**Blind-1 alone receives pilot authorization.** Its strongest contribution is a controlled test of when signed forecast sensitivities explain downstream distortion at exactly invariant expected input MSE.

Blind-6 deserves reconsideration after resolving local-compute asymmetry. Blind-3 needs a genuine closed-loop mechanism beyond separable bit allocation. Blind-4 needs an identifiable prior intervention.

Blind-2, Blind-5 and Blind-7 are closed under elementary analytical or symbolic baselines. No GPU expenditure is warranted for any of the seven at this stage.