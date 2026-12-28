# Round 9 Blind Adversarial Review Dossier (`R9-REV`)

You are an **independent, ruthless, mathematically rigorous hostile reviewer**. Project names, origin groups, and initial rankings have been **stripped**.

**Your mandate**:
1. For EVERY one of the 7 anonymized candidates (`Blind-1` through `Blind-7`), actively try to **KILL IT**:
   - Find a **simpler deflationary explanation**;
   - Name the **single deadliest equal-resource baseline** (equal total forward bits, explicit metadata/feedback bits, equal compute/NFE, equal causal information, classical/linear/DP/FEC/prefix-truncation/posterior-mean baselines);
   - Check EVERY mathematical equation or miniature toy claim **independently in Python** (do NOT trust claims on faith!);
   - Turn every disagreement into a **cheap, falsifiable, pre-registered experimental test** with exact non-negotiable PASS/KILL gates (simultaneous cluster-bootstrap 95% CIs, objective ground-truth metrics — NO PSNR/FID/LPIPS-only factuality claims!).
2. **Score each candidate out of 40** (`Mechanism Clarity /10`, `Resistance to Classical/Trivial Baselines /10`, `Low-Cost Decisive Falsifiability /10`, `3-Minute Explainable 1-2 Year Scientific Depth /10`).
3. **Advance AT MOST 3 candidates (and ALLOW 0 — do NOT pad weak slots!)** that offer the sharpest mechanism separation regardless of whether the outcome is positive OR negative, and where an honest, fast, realistic small-scale DEV experiment (CPU or <= 15 GPU-min on an A800 using frozen pretrained weights or clean exact/small-scale benchmarks!) can cleanly separate `H1` vs `H2`.
4. Remember: **DO NOT assume local datasets** — judge each candidate's ideal public dataset, independent clustering unit, and exact validation feasibility honestly.

---

## Blind-1: Executable Consequences as Semantic Redundancy for Lossy Tool-Calling Streams
- **Scientific question**: When transmitting a multi-step agent tool-call sequence $P$ over an erasure channel with shared initial sandbox state $s$, can a $b$-bit hash of the **observable execution outcome** $u = g_b(\phi(T_P(s)))$ recover correct behavior significantly more efficiently than an equal-$b$-bit hash of **canonicalized syntax** $g_b(\operatorname{canonicalize}(P))$?
- **Mechanism**: Multiple syntactically distinct repairs $P \sim_s Q \iff \phi(T_P(s)) = \phi(T_Q(s))$ collapse into the same observable outcome class. After erasure, the receiver generates a fixed candidate repair list $\mathcal C(r)$ with proposal probabilities, executes them in the sandbox, filters by the $b$-bit hash, and aggregates posterior probability by execution outcome.
- **Competing explanations**: `H1` (Execution-level redundancy exploits semantic multiplicity, growing with # programs per outcome class and vanishing when programs have unique outcomes) vs `H2` (Canonical serialization, grammar-constrained decoding, and compact vocabulary indexing already eliminate syntactic redundancy; plus short $b$-bit hashes cannot prevent rare collision safety failures).
- **Proposed intervention**: Fix identical surviving tokens, identical candidate list $\mathcal C(r)$, identical proposal probabilities, identical sandbox execution budget, and identical $b \in \{2,4,8,12\}$-bit redundancy; flip ONLY the input to the shared hash $g_b(\operatorname{canonicalize}(P)) \leftrightarrow g_b(\phi(T_P(s)))$, allowing BOTH receivers to aggregate posterior probabilities by execution outcome after hash filtering!
- **Prior art**: Multi-agent forensics observational equivalence (`2612.35142v1`, Dec 2026) studies post-hoc attribution, not online forward semantic redundancy; CAV 2013 program synthesis equivalence reduction.
- **Ideal benchmark & metric**: Deterministic tool sandbox + BFCL v3 multi-turn sessions (independent unit = session); exact state + response satisfaction rate, wrong-state mutation rate, stratified by semantic multiplicity.

---

## Blind-2: Negative Marginal Semantic Value in Neural Audio Residual Vector Quantization (RVQ)
- **Scientific question**: In a hierarchical neural audio RVQ codec ($\hat z = q_1 + q_2 + q_3$, where $q_3 = Q_3(z - q_1 - q_2)$ — e.g., EnCodec / DAC), can receiving an **error-free** higher-stage refinement $q_3$ **strictly degrade** spoken-word / phoneme intelligibility when an intermediate stage $q_2$ is erased, beyond what additive waveform synthesis or unfamiliar dropout masks explain?
- **Prediction**: In $\ge 10\%$ of phonetic transition windows, $V(3\mid \{1\}) = L_{\text{word}}(\{1\}) - L_{\text{word}}(\{1,3\}) < 0$ (adding correct $q_3$ increases word/phoneme error when $q_2$ is missing) while $V(3\mid \{1,2\}) > 0$.
- **Competing explanations**: `H1` (Nonlinear waveform synthesis of residual-incompatible codewords $q_1 + q_3$ induces phonetic shifts beyond additive distortion) vs `H2` (Ordinary residual-vector energy cancellation / spectral mismatch / unfamiliar mask pattern; strict RVQ prefix truncation — discarding all stages after the first missing stage and reallocating bits — or mask-aware decoder fine-tuning absorbs everything).
- **Proposed intervention**: Two matched 6-frame windows $A, B$ in a 1-second fixed-bit utterance; $q_1$ everywhere, $q_2$ everywhere except $A$, and 6 stage-3 tokens placed either on $B$ (aligned: $q_1$ on $A$, $q_1+q_2+q_3$ on $B$) or on $A$ (misaligned: $q_1+q_3$ on $A$, $q_1+q_2$ on $B$); ALSO gate already-received $q_3$ on/off at identical transmitted bits and compare nonlinear neural synthesis against an additive-waveform approximation + mask-aware retrained decoder!
- **Prior art**: `MOC-RVQ` (`2401.01272v2`, 2024), `2207.00993v1` (2022), EnCodec (2023), DAC (2023).
- **Ideal benchmark & metric**: Google Speech Commands v2 (speaker-disjoint splits) + frozen pretrained `EnCodec` / `DAC` + frozen ASR/keyword recognizer (verified across independent recognizers); exact command accuracy, targeted confusion rates, negative-marginal-value frequency.

---

## Blind-3: Identical-Marginal Subchannel Permutation Reverses Generative Structural Commitment Order
- **Scientific question**: Can two heterogeneous AWGN subchannels with **identical mean SNR, identical total capacity, and IDENTICAL marginal received distribution** $p(Y_1,Y_2\mid A) = p(Y_1,Y_2\mid B) = \mathcal N(0,I)$ (making zero-pilot blind CSI provably impossible!) force opposite structural commitment orders inside a generative decoder, beating a Wiener-calibrated posterior-mean front end fed to a fixed-order generator?
- **Miniature model**: Independent $X_1, X_2 \sim \mathcal N(0,1)$, $Y_i = \sqrt{\rho_i} X_i + \sqrt{1-\rho_i} Z_i$; Channel A has $(\rho_1,\rho_2)=(0.99,0.01)$, Channel B has $(0.01,0.99)$. For relative depth $S = \operatorname{sign}(X_1-X_2)$, optimal Bayes error with 1-bit profile indicator is `25.00%` vs `31.56%` best blind Bayes (`35.25%` shuffled, `45.51%` wrong profile).
- **Causal contract**: Fixed standardized sender encoder; receiver gets noisy latents + charged 1-bit subchannel-profile control message per block; receiver changes which evidence anchors the first irreversible scene-layout/depth-order generative token; wrong commitment propagates into generated tokens.
- **Competing explanations**: `H1` (Under finite inference compute, adaptive commitment ordering prevents cascading structural errors beyond input calibration) vs `H2` (Analytic Wiener posterior-mean + variance front end fed into a fixed-order generator, OR a redesigned equal-energy static digital/FEC encoder, absorbs 100% of the gain).
- **Proposed intervention**: Swap $(\rho_1,\rho_2)$ at fixed source, total energy, channel uses, and generation compute; give BOTH adaptive-order and fixed-order generators **identical calibrated posterior statistics** $(\mu_i, \sigma_i^2)$ to test if generative commitment order itself adds value beyond Wiener calibration!
- **Ideal benchmark & metric**: Synthetic multi-object scenes with controlled depth/occlusion + post-transmission queried pairs; pairwise depth-order & occlusion-graph accuracy.

---

## Blind-4: Primacy-to-Recency Reversal & Irreversible Rare-Fact Erasure in Diffusion Reverse ODE/SDE
- **Scientific question**: When a diffusion reverse ODE/SDE receiver is given **strictly equal total contradictory evidence** $(+d, -d)$ applied in two fixed reverse-time guidance windows, does nonlinear bistable semantic commitment cause a **primacy-to-recency sign reversal** in $D(d) = P(\hat F=1\mid +d,-d) - P(\hat F=1\mid -d,+d)$ as amplitude $d$ increases — a signature mathematically impossible for *any* time-dependent linear log-odds weighting + monotone calibration?
- **Analytical toy model**: If intervening reverse dynamics transport a semantic coordinate through a bistable nonlinearity $g(z) = m\tanh(\kappa z)$ with $m\kappa > 1$, the residual after opposing impulses is $R(d) = m\tanh(\kappa d) - d$, which is **positive (primacy)** for $0 < d < d_c$ and **negative (recency)** for $d > d_c$!
- **Competing explanations**: `H1` (Nonlinear semantic basin commitment makes later evidence state-dependent, causing a true sign reversal in $D(d)$ across $d$) vs `H2` (Time-dependent linear evidence gains $g_1(t_1) d - g_2(t_2) d = (g_1 - g_2)d$ followed by any monotone calibration — which ALWAYS has constant sign for all $d > 0$!).
- **Proposed intervention**: Give the diffusion receiver identical paired initial noise and identical total evidence $(+d, -d)$, exchanging ONLY their temporal application order across two fixed denoising windows; sweep conflict amplitude $d$ and compare against a scalar Bayesian log-odds decoder with learned time-dependent gains $(g_1, g_2)$, prior intercept, and monotone calibration.
- **Prior art**: Limited-interval CFG (`2404.07724`, NeurIPS 2024), dynamical regimes of diffusion (Biroli et al., Nature Comm. 2024), `AnyEnhance2` (`2612.37562v1`, Dec 2026).
- **Ideal benchmark & metric**: Imbalanced rare-attribute factual benchmark (`CLEVR-CoGenT` or real rare-attribute image pairs with frozen `SD1.5` / conditional diffusion + verifiable attribute/color-shape ground truth); rare-attribute preservation, critical reversal amplitude $d_c$, excess factual risk vs known Bayesian posterior.

---

## Blind-5: Irreversible Cross-Scale Hallucination Persistence in Visual Autoregressive (`VAR`) Decoding After Exact Coarse Restoration
- **Scientific question**: When an uncertain/delayed coarse-scale token in a next-scale autoregressive model (`VAR`) is tentatively predicted wrong, conditions $h$ subsequent fine scales, and is **later restored to the exact true coarse token before final VQ rendering** (so both arms receive the **EXACT SAME final source tokens & bits!**), do generated fine-scale descendants irreversibly reinforce the original factual hallucination?
- **Prediction**: Matched for scale, token frequency, and direct VQ reconstruction damage, high-amplification coarse tokens exhibit persistent count/attribute/spatial-relation error $A(h)$ that grows with tentative lifetime $h$ and survives exact coarse restoration — disappearing only if descendants are rolled back and regenerated.
- **Competing explanations**: `H1` (Autoregressive self-reinforcement: generated descendants become coherent supporting evidence for the wrong hypothesis, making arrival order & descendant rollback essential even at identical received bits) vs `H2` (Ordinary coarse-scale energy/residual-norm + token surprisal UEP, or direct multi-scale VQ renderer sensitivity reproducible by a parallel feedforward fine-scale predictor without autoregressive feedback).
- **Proposed intervention**: Combined equal-received-set arrival-order & context-only intervention: swap which of two direct-damage-matched coarse tokens arrives early vs delayed (restoring both before final rendering!), AND in the context-only arm supply identical coarse AND intermediate maps to the final VQ renderer so the ONLY causal pathway is through later generated descendants!
- **Prior art**: `K2N` (`2608.01823v2`, Aug 2026), Adversarial Error Correction for VAR (`2605.24843v1`, May 2026), `VAR` (NeurIPS 2024).
- **Ideal benchmark & metric**: `CLEVR` / verifiable spatial-count-attribute benchmark with pretrained/domain `VAR`; exact object-count error, attribute/spatial-relation errors, factual recovery vs correction delay $h$, vs residual-norm + surprisal UEP and parallel feedforward predictor.

---

## Blind-6: Equal-Erasure Temporal Loss Correlation Flips Neural Video Identity Refresh vs Motion Residual
- **Scientific question**: Following the exact same lost reference-frame NACK under identical 50% marginal per-slot erasure rate, does persistent vs alternating temporal loss correlation ($P(E_2=1\mid E_0=1) = 0.9$ vs $0.1$) invert the optimal neural video decision between persistent identity intra-refresh and deadline-bound immediate motion residual — AND beat a profile-aware classical RD dynamic program + streaming codes?
- **Miniature model**: 3 slots (slot 0 identity ref, slot 1 guaranteed recovery, slot 2 uncertain future repair). After $E_0=1$, 1 bit fits either perishable gesture $G$ or repairable identity $R$ with $L = \mathbf 1[\hat G \ne G] + 2\mathbf 1[\hat R \ne R]$. Refresh loss $= 0.5$, motion loss $= 1 - p$ where $p = P(E_2=0\mid E_0=1)$; policy flips at $p=0.5$, yielding `-40%` expected loss (`0.15` vs `0.25` static/shuffled with ACK).
- **Causal contract**: Sender sees causal video, 1 profile bit, and 1 ACK/NACK bit (2 reverse bits total); decides identity refresh vs motion residual; wrong decision either causes persistent track swaps or permanently misses a deadline-bound event.
- **Competing explanations**: `H1` (Nonlinear persistent identity uncertainty in generative video decoders requires learned state-aware recovery beyond age-based refresh) vs `H2` (A profile-aware finite-horizon classical RD dynamic program over intra-refresh, motion residual, retransmission & streaming parity — plus `GRACE` NSDI24 & `Tube-Structured Semantic HARQ` GLOBECOM26 `2612.23055v1` — explains 100% of the gain).
- **Ideal benchmark & metric**: `TAP-Vid-Kubric` / multi-object tracking sequences (independent unit = video sequence); identity switches, track recovery time, deadline event recall.

---

## Blind-7: Joint Factual Inconsistency Despite Exact Marginal Calibration in Rectified Flow
- **Scientific question**: In a conditional Rectified Flow receiver decoding correlated factual attributes $(A,B) \in \{(0,0),(1,1)\}$ from an uncertain posterior $Z\mid y \sim \operatorname{Bernoulli}(q)$, does independently refreshing posterior conditioning draws $Z_t \sim \operatorname{Bernoulli}(q)$ across ODE integration steps create up to $P(\hat A \ne \hat B) = 2q(1-q)(1-\rho)$ impossible combinations (up to 50% at $q=0.5$!) while keeping BOTH individual attributes perfectly calibrated?
- **Competing explanations**: `H1` (Temporally fragmented semantic commitment across ODE time windows embeds mutually incompatible posterior hypotheses into one sample) vs `H2` (Velocity field averages over fluctuating conditioning or commits attributes jointly; AND two trivial baselines — conditioning every step on the posterior-mean embedding, OR drawing a single persistent posterior sample $Z_t \equiv Z$ once before ODE integration — completely eliminate the problem without any new algorithm!).
- **Proposed intervention**: Manipulate ONLY the temporal persistence correlation $\rho$ of identically distributed per-step posterior draws $Z_t \sim \operatorname{Bernoulli}(q)$ across windows identified on validation data, comparing against posterior-mean conditioning and single persistent posterior draw $Z_t \equiv Z$.
- **Ideal benchmark & metric**: `3D Shapes` with linked factor pairs; impossible-combination rate, marginal vs joint Brier score, joint posterior TV distance.

---

## Output Format Required
1. **Independent Python Math Audit** of every analytical claim across `Blind-1..7`.
2. **Per-Candidate Hostile Critique & Score (`/40`)**: Simpler explanation, single deadliest equal-resource baseline, fatal flaws (if any), and decisive falsification design.
3. **Final Ranked Verdict Table**: `ADVANCE_DEV` (at most 3, may be 0!), `DEFER`, or `KILL`, WITH exact non-negotiable pre-registered PASS/KILL gates (effect sizes, simultaneous cluster CIs, bit/compute/feedback accounting, zero-holdout rules) for every advanced candidate!
