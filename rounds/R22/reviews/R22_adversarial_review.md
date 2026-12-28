# R22-REV — Blind Hostile Adversarial Review

**Cycle 6 · Round 22 — Cross-Domain Mechanism Transfer**

## 1. Portfolio decision

**Authorize exactly ONE Stage-1 pilot — `Blind-6`.**

The second slot remains vacant. Several candidates contain interesting experimental questions, but their proposed experiments would have difficulty distinguishing a transferred scientific mechanism from a familiar optimization effect.

| Candidate | Depth /10 | Novelty /10 | Falsifiability /10 | PhD potential /10 | Total /40 | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Blind-1 | 7 | 5 | 7 | 6 | **25** | DEFER |
| Blind-2 | 8 | 7 | 6 | 7 | **28** | DEFER |
| Blind-3 | 7 | 7 | 6 | 6 | **26** | DEFER |
| Blind-4 | 6 | 5 | 7 | 5 | **23** | KILL |
| Blind-5 | 6 | 4 | 5 | 4 | **19** | KILL |
| Blind-6 | 9 | 8 | 9 | 8 | **34** | **ADVANCE** |
| Blind-7 | 8 | 7 | 7 | 8 | **30** | DEFER |

| Authorization | Decision |
|---|---|
| Authorized pilot | `Blind-6` |
| Maximum aggregate compute | **15.0 CPU-min** |
| Authorized GPU compute | **0.0 GPU-min** |
| Locked confirmation holdouts | **ZERO** |
| Second pilot slot | VACANT |
| Automatic Stage-2 authorization | NONE |

The numerical witnesses for Blind-5 and Blind-6 have been independently checked. I also enumerated the finite-history statistical control for Blind-6, which exposes an important weakness in its original claim.

The literature novelty assertions remain dossier claims. Keyword absence in neighboring papers receives no independent novelty credit.

---

# 2. Individual hostile reviews

## Blind-1 — Compensatory Mutation Coding

### 1. Simpler explanation / confounder

**Negative epistasis occurs naturally in a perfectly linear decoder.**

Let \(e_0\) denote the original reconstruction residual and \(d_i,d_j\) the waveform perturbations produced by dropping two tokens. Under linear superposition and squared distortion,

\[
D_{-ij}=\|e_0+d_i+d_j\|^2.
\]

Consequently,

\[
\epsilon_{ij}=2\langle d_i,d_j\rangle.
\]

Ordinary destructive interference generates negative epistasis, including reciprocal compensation. The prevalence of compensatory pairs alone establishes almost nothing about neural decoder interactions.

The genuinely interesting quantity is

\[
r_{ij}=y_{-ij}-y_{-i}-y_{-j}+y_\varnothing.
\]

Even a substantial interaction residual is insufficient unless it changes which allocation should be transmitted.

Additional vulnerabilities include overlapping decoder receptive fields, framewise decisions that interact across time, and an allocation index consuming approximately 7% of the proposed stream.

### 2. Deadliest baseline

**Direct latent-vector cancellation with exhaustive six-way selection.**

Select the retained codebooks minimizing latent reconstruction error, using the same 43-bit representation and no candidate waveform decoding.

If this matches the treatment, the expensive neural interaction search loses its practical justification.

### 3. Decisive kill experiment

Use 24 unlocked LibriSpeech speakers with fixed, paired utterances.

Compare four complete reconstructed streams.

1. Fixed prefix, 40 bits/frame.
2. Latent cancellation, 43 bits/frame.
3. Linear waveform-superposition selection, 43 bits/frame.
4. Actual nonlinear decoded selection, 43 bits/frame.

Include a deterministic prefix-depth time-sharing control averaging 43 bits/frame where supported.

Measure independent ASR error on complete utterances, aggregated by speaker. Separately report selection disagreement and actual interaction residual magnitude.

**Kill** if the nonlinear selector fails to reduce speaker-aggregated recognition error by at least 3% relative to both cancellation controls, or fails to outperform the rate-matched prefix allocation.

A negative result would identify how much apparent neural compensation is ordinary representational cancellation.

### 4. Score

**7 + 5 + 7 + 6 = 25/40**

### 5. Verdict — `DEFER`

The nonlinear residual question is legitimate. The proposed genetic interpretation currently adds little beyond familiar interaction analysis.

---

## Blind-2 — Schur-Complement Boundary-Response Preservation

### 1. Simpler explanation / confounder

**The proposed evaluation risks rewarding the exact operator used by the treatment.**

For harmonic interior nodes without interior sources,

\[
L_{II}u_I=-L_{IB}u_B,
\]

and eliminating them gives

\[
S_Tu_B=
\left(L_{BB}-L_{BI}L_{II}^{-1}L_{IB}\right)u_B.
\]

Preserving this operator is mathematically aligned with preserving external Random-Walker behavior.

That is a sound engineering principle. The scientific risk is circular evaluation.

Three additional problems are serious.

- Interior scribbles introduce source terms or modified constraints that the original Schur complement does not preserve.
- Normalized Schur distortion and unnormalized graph distortion have different scale sensitivities.
- Equal restored tile counts do not guarantee equal compressed bitstreams.

The Frobenius norm also weights boundary directions that future queries may rarely excite.

### 2. Deadliest baseline

**Direct expected downstream-response sensitivity estimated with encoding-time random probe queries.**

Rank tiles by the expected external segmentation change caused by their restoration, using independent synthetic probe scribbles.

This directly approximates the intended downstream utility without requiring a PDE-inspired surrogate to be uniquely informative.

### 3. Decisive kill experiment

Use 20 unlocked natural images, a fixed coarse codec, and identical serialized refinement budgets.

Compare normalized local graph error, Schur error, and direct probe sensitivity.

Generate disjoint post-encoding query families.

- Exterior-only scribbles.
- Interior-crossing scribbles.
- Independent non-harmonic segmentation queries.

Measure off-tile prediction changes against the uncompressed receiver, segmentation IoU against annotations, actual bytes, and encoder time.

**Kill the transferable mechanism** if gains disappear outside exterior-only harmonic queries or if direct probe sensitivity matches Schur selection within 1 percentage point while requiring comparable computation.

### 4. Score

**8 + 7 + 6 + 7 = 28/40**

### 5. Verdict — `DEFER`

A credible research direction remains in query-independent operator preservation. The present experiment cannot adequately separate mathematical sufficiency for one solver from broadly reusable semantic information.

---

## Blind-3 — Auditory Continuity and Phonemic Restoration

### 1. Simpler explanation / confounder

**Sample permutation does not isolate perceptual continuity.**

Rearranging identical noise and silence samples changes acoustic properties that a speech encoder directly observes.

- Spectrotemporal modulation.
- Noise-to-silence transition count.
- Energy in individual analysis windows.
- Boundary masking and surviving coarticulation.
- Distribution of evidence around the erased word.

A larger prompt susceptibility could arise from a conventional reduction in acoustic evidence.

There is also a construct-validity problem. Teacher-forced prompt susceptibility measures conditional score movement. It does not establish perceptual restoration or operationally harmful hallucination.

### 2. Deadliest baseline

**Zero-bit textual-context reset.**

Remove the contextual prompt and measure both dangerous wrong-command decisions and ordinary recognition utility.

If the unsafe behavior disappears without material clean-command degradation, the proposed communication problem has an extremely cheap defense.

### 3. Decisive kill experiment

Use 80 real minimal-pair commands, paired across speaker, word, prompt polarity, and noise seed.

Test continuous noise, interrupted noise, silence, and an additional interrupted condition with fixed boundary samples and randomized interior gap positions.

Include both prompt directions and context reset. Score complete competing continuations with consistent tokenization and also record actual decoded commands.

Measure the paired interaction

\[
\Delta G=G_{\mathrm{continuous}}-G_{\mathrm{interrupted}}.
\]

**Kill** if median \(\Delta G<0.5\) nat, if the effect disappears under boundary-controlled rearrangement, or if confidently wrong commands fail to increase.

Separately terminate the semantic-communication defense claim if context reset removes the excess errors at negligible utility cost.

### 4. Score

**7 + 7 + 6 + 6 = 26/40**

### 5. Verdict — `DEFER`

This could become a useful speech-receiver robustness paper. The proposed manipulation still bundles several ordinary acoustic explanations, and its communication contribution remains weak.

---

## Blind-4 — Frustrated Triangles in VLMs

### 1. Simpler explanation / confounder

**The proposed detector is a local inconsistency statistic on a ranking problem.**

For an actual probability distribution over strict total orders,

\[
1\leq p_{AB}+p_{BC}+p_{CA}\leq2.
\]

A violation establishes incompatibility with coherent ranking marginals. It does not identify which edge is wrong.

A confident cyclic triangle with equal edge strengths illustrates the attribution failure. Every edge receives the same frustration contribution, although ground truth may contradict only one edge.

Further, order-sensitive prompting can produce apparent frustration through response bias. Averaging prompt orders can conceal the very disagreement signal that would outperform frustration.

The confidence-matched permutation control is particularly weak. It destroys graph structure that any competent statistical ranking method could exploit.

### 2. Deadliest baseline

**Exact leave-one-edge-out inference over all 720 depth permutations.**

For each target edge, use the other 14 pairwise observations to construct a ranking-consistency prediction. Compare this with the target edge's reported probability.

This uses identical model outputs and requires no additional VLM inference.

### 3. Decisive kill experiment

On 24 unlocked RGB-D scenes, obtain all 30 directed responses per scene.

Compare confidence, order-swap disagreement, triangle frustration, and exact leave-one-edge-out ranking inconsistency.

Evaluate factual edge-error detection using scene-level aggregation, excluding invalid depth and preregistered near-ties.

**Kill** if fewer than 10% of triangles violate the bounds by 0.1, or if frustration fails to improve AUROC by 0.05 over the strongest competing detector.

Also report selective risk at identical retained-edge coverage.

### 4. Score

**6 + 5 + 7 + 5 = 23/40**

### 5. Verdict — `KILL`

The statistical-mechanics interpretation does not provide a sufficiently distinctive inference principle. The strongest classical competitor is computationally trivial at the proposed graph size.

---

## Blind-5 — Channel-Dependent Meaning of a One-Bit Question

### 1. Simpler explanation / confounder

**The analytical reversal is real. The signaling advantage is compromised by the feedback contract.**

The witness reduces to optimizing a finite decision codebook under different joint packet-success probabilities.

Let

\[
q=P(S_1S_2).
\]

At marginal success probability 0.5, repetition succeeds with probability \(1-q\), while a two-token complementary request succeeds with probability \(q\).

Independent calculation gives the following results under the dossier's completion model.

| Feedback policy | IID \(q=0.25\) | Bursty \(q=0.45\) | Equal-mixture mean |
|---|---:|---:|---:|
| Isolate A | 0.4725 | 0.3755 | 0.4240 |
| Isolate B | 0.4725 | 0.3465 | 0.4095 |
| Isolate C | 0.4075 | 0.4815 | 0.4445 |
| Adaptive partition | 0.4725 | 0.4815 | **0.4770** |
| Direct request ID | **0.5650** | **0.5130** | **0.5390** |

The advertised 3.25-point improvement is correct against the best fixed binary partition.

However, **two bits already identify all three requests**. The direct-ID policy beats the adaptive partition by 6.2 percentage points on average.

There is a second problem. If both terminals know the regime, they can pre-agree on a regime-indexed binary codebook. The resulting mechanism is conventional state-dependent quantization. If the receiver communicates a separate partition ID, that signaling must be charged.

Increasing the number of intentions fixes the most obvious bypass but does not establish scientific novelty.

### 2. Deadliest baseline

**Optimal unrestricted \(2^b\)-message feedback quantizer with channel-adaptive forward coding.**

For the witness, this reduces to direct request-ID signaling.

The baseline must receive the same total feedback budget, including partition identity and any auxiliary signaling.

### 3. Decisive kill experiment

Use at least 16 real task intentions with graded completion utility. Enumerate all binary partitions for the genuine one-bit comparison and benchmark against an unrestricted feedback encoder at the actual charged rate.

Hold sender regime knowledge fixed throughout.

Compare regime-dependent and regime-independent intention quantizers under identical forward action classes, evaluating both binary completion and continuous distortion.

**Kill** if the advantage disappears under unrestricted signaling, graded utility, or shared regime-indexed codebooks.

### 4. Score

**6 + 4 + 5 + 4 = 19/40**

### 5. Verdict — `KILL`

The toy witness establishes a decision-theoretic reversal. It does not establish a distinctive semantic-feedback mechanism capable of surviving ordinary signaling optimization.

---

## Blind-6 — Active Perception Under Higher-Order Outages

### 1. Simpler explanation / confounder

**The analytical reversal follows from a third-order interaction in subset utility.**

The important scientific question is whether that interaction has appreciable magnitude in real multiview perception.

Let \(U(S)\) denote the expected utility from receiving sensor subset \(S\). Define

\[
\kappa_3=
U(123)-U(12)-U(13)-U(23)
+U(1)+U(2)+U(3)-U(\varnothing).
\]

For delivery distributions sharing all first- and second-order moments,

\[
\mathbb{E}_H[U]-\mathbb{E}_L[U]
=(t_H-t_L)\kappa_3,
\]

where \(t=P(S_1S_2S_3)\).

Here,

\[
t_H-t_L=0.0625.
\]

This gives an exact mechanism-specific prediction.

If real feature fusion yields negligible third-order utility, the channel effect must be negligible, regardless of the sophistication of the coordinator.

The dossier's witness checks out.

| Quantity | Env L | Env H |
|---|---:|---:|
| Marginal success | 0.5 | 0.5 |
| Pairwise success | 0.375 | 0.375 |
| Triple success | 0.28125 | 0.34375 |
| Third-view marginal utility | 0.064 | 0.096 |
| Alternative-object utility | 0.080 | 0.080 |
| Optimal action | AAB | AAA |

**Important correction to the original claim.** Identical population moments do not imply that every controller observing empirical first- and second-order statistics is blind to the regime.

For 16 independent historical blocks drawn from a persistent regime, I exhaustively enumerated the 245,157 possible eight-mask count vectors.

| Available historical information | Optimal balanced regime classification |
|---|---:|
| Population first and second moments alone | 50.00% |
| Empirical three single and three pair counts | **78.17%** |
| Complete empirical mask counts | **90.73%** |

The restricted controller can exploit the distribution of its empirical statistics. Consequently, the stronger comparison is essential.

### 2. Deadliest baseline

**Bayes-optimal causal allocation using only empirical single-delivery and pair-delivery count summaries.**

This controller receives the same historical window and source information as the treatment.

A comparison against a static controller alone would materially exaggerate the benefit of explicitly retaining higher-order information.

### 3. Decisive kill experiment

Estimate all eight subset utilities from real multiview classification features, evaluate both delivery laws exactly, and compare causal policies using the complete historical likelihood against the optimal restricted-history likelihood.

The discriminating hypotheses are precise.

- **H1:** Realistic multiview utility contains sufficient third-order interaction to reverse allocation over a meaningful range of source priorities, with exploitable causal value beyond empirical lower-order statistics.
- **H2:** Realistic fusion makes that interaction too small, or the restricted historical summary already captures nearly all usable decision information.

Either outcome establishes a quantitative boundary for higher-order channel modeling.

### 4. Score

**9 + 8 + 9 + 8 = 34/40**

### 5. Verdict — `ADVANCE`

This candidate has the cleanest connection between an analytically identifiable quantity, a real representation-level experiment, a strong statistical competitor, and an informative negative result.

Mandatory gates appear in Section 3.

---

## Blind-7 — Pore-Throat Percolation for Navigable Maps

### 1. Simpler explanation / confounder

**The volume-product score is exactly a connected-pair counting identity.**

When two disjoint components of sizes \(V_1,V_2\) merge,

\[
\binom{V_1+V_2}{2}
-\binom{V_1}{2}
-\binom{V_2}{2}
=V_1V_2.
\]

Thus, for uniformly sampled endpoints, the proposed score directly counts newly connected unordered pairs at that merge.

This is a strong objective-alignment argument. It also weakens the novelty claim based on porous-media physics.

The difficult issue is whether a merge measured on the original clearance filtration predicts the actual benefit of transmitting one refinement block into a compressed map.

Several mechanisms can break that correspondence.

- Multiple blocked constrictions may require simultaneous refinement.
- A selected block may restore only part of a traversable passage.
- Equal-clearance plateaus can make sequential union-find scores depend on arbitrary processing order.
- Unknown robot radii change which merges matter.
- Uniform endpoint sampling favors the volume-product objective by construction.

### 2. Deadliest baseline

**Direct greedy marginal reachable-pair gain on the actual decoded conservative map.**

For each candidate block, estimate the increase in reachable endpoint pairs caused by restoring that block, aggregated over the same radius distribution.

This directly targets the downstream objective while accounting for the current compressed topology.

### 3. Decisive kill experiment

Use eight independent unlocked 3D maps and fixed \(96^3\) crops.

Compare geometric selection, local clearance, volume-product selection, and direct decoded-map marginal connectivity gain.

Require identical candidate blocks, serialized byte budgets, reconstruction rules and clearance conventions. Process equal-clearance plateaus jointly.

Evaluate 100 unseen endpoint pairs per map at three radii, separately reporting uniform and region-balanced endpoint sampling.

**Kill** if volume weighting fails to improve collision-free success by 5 percentage points over local clearance, increases collisions, or offers neither meaningful performance nor encoder-cost advantage over direct marginal connectivity selection.

### 4. Score

**8 + 7 + 7 + 8 = 30/40**

### 5. Verdict — `DEFER`

This is the strongest reserve candidate. Its practical story is compelling. However, the proposed local-clearance ablation leaves a major classical objective-aware baseline untested, and the feasibility of including that baseline within 15 CPU-min remains unestablished.

I would preserve this candidate for a redesigned pilot.

---

# 3. Binding Stage-1 authorization — Blind-6 only

## Compute and data contract

**Maximum compute is exactly 900 aggregate CPU-seconds, equivalent to 15.0 CPU-min. No GPU allocation is authorized.**

All feature extraction, fitting, inference, enumeration and analysis count toward this limit. Use single-threaded numerical execution. No hidden parallel compute or uncharged feature-generation run is permitted.

Use an explicitly unlocked development copy of [Columbia COIL-100](https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php). Its 100 physical objects and 72 poses per object support controlled real multiview evaluation, as documented in the [original technical report](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nene_TR96_2.pdf).

The following thresholds and experimental choices are reviewer-imposed preregistration requirements. The dossier did not supply an existing S1–S5 template.

## Mandatory Stage Gates — verbatim

### `S1 — DATA, CONTRACT AND MOMENT INTEGRITY`

> Use only unlocked COIL-100 development data. Freeze all splits, feature definitions, sensor poses, utility definitions, priority weights, history lengths and policies before observing comparative results. Use three acquisitions per episode, no within-block inter-sensor communication, no future delivery information and a one-block decision deadline. Enumerate all eight delivery masks under both supplied channel laws. Verify every single and pair moment agrees to absolute tolerance \(10^{-10}\), and verify triple moments equal 0.28125 and 0.34375 respectively. Verify the original analytical allocation witness to absolute tolerance \(10^{-9}\). Open ZERO locked confirmation holdouts.

**`KILL_STOP`** — Any moment mismatch, witness mismatch, source leakage, unavailable authorized development data, or violation of the acquisition contract terminates the pilot. Record implementation failure separately from scientific rejection.

**Cumulative cap — 60 CPU-seconds.**

### `S2 — REAL MULTIVIEW UTILITY AND THIRD-ORDER INTERACTION`

> Use all 100 COIL-100 object identities. Index poses from 0 through 71. Assign pose indices modulo three to gallery, calibration and development evaluation respectively. Resize images to \(16\times16\) RGB and use flattened 768-dimensional features. Use a fixed nearest-template classifier with common-pose multiview matching, temperature calibrated exclusively on the calibration split. Evaluate three-view spacings of 30°, 60° and 120°. Evaluate every received subset, including the empty subset with uniform class prior. Use mean reduction in multiclass negative log-likelihood relative to the empty subset as primary utility. Normalize each spacing by its positive mean single-view utility. Calculate the complete third-order finite difference and verify the predicted channel-dependent utility difference against direct eight-mask evaluation.

**`KILL_STOP`** — Stop if single-view utility is nonpositive, the utility identity fails beyond \(10^{-8}\), or every spacing satisfies

\[
|\kappa_3|<0.08
\]

in normalized units.

The last threshold implies an environment-dependent utility displacement below 0.005 normalized units for every spacing. This is a substantive negative result about the evaluated fusion model.

**Cumulative cap — 480 CPU-seconds.**

### `S3 — ALLOCATION REVERSAL WITHOUT PRIORITY CHERRY-PICKING`

> Compare AAA against AAB with independent object identities and additive task utility. Apply priority weight 1 to object A and weight \(w\) to object B. Evaluate the complete preregistered grid \(w=0.01,0.02,\ldots,1.00\). Compute allocation values by exact enumeration of the eight delivery masks. Report the complete reversal interval for each spacing, including its width, direction and minimum action margin. Use 1,000 paired object-level bootstrap resamples with seed 2206. Include both fixed allocations, the optimal channel-blind mixture and the true-regime oracle.

Define

\[
D_e(w)=V_e(AAA)-V_e(AAB).
\]

A robust reversal requires

\[
D_L(w)D_H(w)<0
\]

and

\[
\min(|D_L(w)|,|D_H(w)|)\geq0.002.
\]

**`KILL_STOP`** — Stop unless at least two of the three spacings exhibit robust reversal over at least three consecutive grid weights, with at least 90% bootstrap support for both action signs at one shared grid weight.

Do not substitute a different task weight after examining results.

**Cumulative cap — 600 CPU-seconds.**

### `S4 — CAUSAL HISTORY AND LETHAL STATISTICAL CONTROLS`

> Assume equal prior probability of the two persistent channel regimes. Use historical delivery blocks conditionally independent given the regime, with history lengths 4, 8 and 16. Compute exact expected decision utility by multinomial enumeration of historical mask counts. All policies must use identical source information and the same historical horizon. Fit policy utility estimates using calibration data only and evaluate on development data. Test the full-history Bayesian controller, the optimal Bayesian controller restricted to the three empirical single counts and three empirical pair counts, the optimal static controller, a direct empirical-mask expected-utility controller and the true-regime oracle. Include conditional history shuffling that preserves the six lower-order counts while destroying residual regime information. Include an independent-delivery channel sanity control.

The restricted-history controller must aggregate likelihoods over all full count vectors producing the same six statistics.

At history length 16, its balanced regime classification accuracy must reproduce approximately 78.17%, while full-history classification must reproduce approximately 90.73%.

**`KILL_STOP`** — Stop if either accuracy differs by more than 0.1 percentage point, if the full-history treatment fails to beat the restricted Bayesian controller by 0.001 normalized utility at history length 16, or if its advantage over the best static allocation is below 0.002.

Apply these utility thresholds to the same qualifying priority weight and spacings from S3. Require the conditional shuffle to eliminate at least 80% of the incremental advantage over the restricted controller.

**Cumulative cap — 810 CPU-seconds.**

### `S5 — ROBUSTNESS, NEGATIVE CONTROLS AND FINAL DECISION`

> Repeat the decisive comparisons with identical duplicated views as a redundancy control and with a late-fusion classifier obtained by averaging calibrated single-view class probabilities. Report all spacings, all priority weights, all historical horizons, both receiver families, every baseline, object-level uncertainty and actual aggregate CPU time. Report the exact decomposition linking the observed shift to the third-order finite difference. Preserve zero access to locked confirmation holdouts. Record one final outcome of PASS, KILL_STOP-SCIENTIFIC or KILL_STOP-IMPLEMENTATION.

**`KILL_STOP`** — Stop without advancement if the primary result depends on only one receiver family, if the analytical decomposition fails, if a required baseline is omitted, if causal information leaks, or if aggregate CPU consumption reaches 900 seconds before completion.

A `PASS` requires simultaneous satisfaction of S1 through S5. It authorizes consideration for subsequent review only.

**Final cumulative cap — 900 CPU-seconds.**

---

## 4. Mandatory control matrix for the authorized pilot

| Control | Scientific question | Mandatory |
|---|---|---|
| Fixed AAA | Does permanent exploitation suffice? | YES |
| Fixed AAB | Does permanent exploration suffice? | YES |
| Optimal static allocation | Is adaptation valuable at all? | YES |
| True-regime oracle | What is the maximum available adaptation value? | YES |
| Population first/second-moment controller | Does the analytical indistinguishability argument hold? | YES |
| **Empirical first/second-count Bayesian controller** | Does higher-order history add usable information? | **YES — LETHAL** |
| Direct empirical-mask controller | Is explicit higher-order modeling necessary? | YES |
| Conditional history shuffle | Does the incremental history information cause the gain? | YES |
| Independent delivery | Does the mechanism disappear when channel laws coincide? | YES |
| Duplicated views | How does extreme redundancy affect the interaction? | YES |
| Alternative late fusion | Is the effect receiver-specific? | YES |

Cross-block interleaving and sensor-side shared coding remain outside this pilot's explicitly fixed one-block, communication-isolated acquisition contract. Any subsequent practical deployment claim must revisit both.

---

## 5. Scientific interpretation of possible outcomes

| Observed outcome | Scientific conclusion |
|---|---|
| Negligible real-feature \(\kappa_3\) | Higher-order channel differences have a quantitatively bounded effect under the evaluated perception model. |
| Large \(\kappa_3\), no meaningful allocation reversal | Higher-order utility sensitivity exists but is insufficient to justify a sensing-policy change. |
| Oracle reversal, negligible causal gain | The limiting factor is regime estimation from finite historical observations. |
| Restricted controller matches full history | Lower-order empirical summaries capture nearly all practically useful regime information. |
| Direct empirical-mask controller matches Bayesian treatment | The information matters, while explicit parametric channel modeling adds little. |
| Robust reversal and incremental causal gain | Higher-order delivery information changes real multiview acquisition decisions under the stated contract. |

These outcomes support different scientific conclusions. A computational timeout or missing dataset establishes none of them.

---

# 6. Final ruling

**ADVANCE — Blind-6 only.**

**DEFER — Blind-1, Blind-2, Blind-3, Blind-7.**

**KILL — Blind-4, Blind-5.**

Blind-6 earns the single authorization because its mechanism admits an exact quantitative decomposition and a realistic statistical falsifier. Its most interesting potential result may be a negative one establishing when higher-order outage statistics cease to have actionable value in perception.

**Total authorized expenditure — 15.0 CPU-min.**

**Locked confirmation holdouts authorized — ZERO.**

**No second pilot. No automatic continuation.**

This review authorizes an experiment. It does not claim that the real-feature pilot has already passed.