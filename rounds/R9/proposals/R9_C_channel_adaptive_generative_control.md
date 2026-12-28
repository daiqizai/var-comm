# R9-C — Equal reliability, opposite AI decisions

I would pursue four questions, each targeting a different decision inside the AI system.

| Proposal | Exactly matched reliability | Hidden difference | Decision that flips |
|---|---|---|---|
| **1. Visual token geometry** | 50% packet erasure | Joint packet survival | Overlapping semantic descriptions ↔ complementary refinements |
| **2. Generative scene ordering** | Identical mean SNR | Location of reliable evidence | Which evidence determines the first structural commitment |
| **3. Neural video recovery** | 50% erasure on each vulnerable slot | Temporal loss correlation | Restore identity ↔ transmit current motion |
| **4. Speculative speech generation** | Mean delay of two ticks, 100% timely delivery | Arrival-time distribution | Shared generative prefix ↔ speculative branches |

**Research standard.** Each proposal below contains a calculable miniature problem establishing the decision inversion. The larger scientific question is whether that inversion survives realistic learned representations and strong classical alternatives. The numerical results are analytical constructions, not claimed experimental findings.

---

## 1. When should visual tokens describe the same thing differently?

**Scientific question.** Can a generative image codec learn fundamentally different semantic quantization geometries depending on packet-loss correlation, even when every individual packet has exactly the same delivery probability?

### Causal contract

| Requirement | Specification |
|---|---|
| **Who observes what** | Sender observes the image and a one-bit channel-profile indicator. Receiver observes that indicator and the received packet mask. |
| **When** | The receiver communicates the known link profile before encoding, costing **one feedback bit per image**. Neither endpoint knows future erasures. |
| **AI decision** | Choose overlapping, independently meaningful visual descriptions or complementary latent refinements. |
| **Wrong-decision cost** | Complementary tokens can become ambiguous in isolation. Excessive overlap permanently wastes joint reconstruction capacity. |

### Phenomenon and quantitative prediction

Transmit two equal-sized packets. Let \(q\) denote their joint survival probability.

| Reception outcome | Independent channel | Correlated channel |
|---|---:|---:|
| Both received | 0.25 | 0.48 |
| Only first | 0.25 | 0.02 |
| Only second | 0.25 | 0.02 |
| Neither | 0.25 | 0.48 |

Both channels deliver exactly one packet on average. Each individual packet has 50% reliability.

For an explicit miniature problem, let an object's horizontal position be uniformly distributed over \(X\in\{0,\ldots,7\}\). Each packet carries one bit. Minimize position MSE using the optimal conditional-mean decoder.

Exhaustively enumerating all \(256^2\) deterministic encoder pairs gives two different optima.

- **Independent channel:** staggered semantic thresholds, \(b_1=\mathbf1[X<3]\), \(b_2=\mathbf1[X<5]\).
- **Correlated channel:** complementary binary partitions, \(b_1=\mathbf1[X<4]\), \(b_2=\mathbf1[X\bmod4<2]\).

| Encoder | Independent MSE ↓ | Correlated MSE ↓ |
|---|---:|---:|
| Staggered thresholds | **2.2031** | 2.8500 |
| Complementary partitions | 2.7500 | **2.7500** |

Under an equally weighted mixture, the best static encoder achieves **2.5266**, while profile adaptation achieves **2.4766**. Randomly shuffling the profile gives **2.6383**.

The interesting discovery is that independent losses favor two distinct but overlapping semantic descriptions. Simple repetition is suboptimal.

### Competing explanations

- **H1 — Learned semantic geometry.** The optimal neighborhoods of a visual codebook depend on the joint distribution of available descriptions. Object identity, spatial relationships and fine appearance require different overlap structures.
- **H2 — Classical multiple-description coding.** Optimized scalar/vector quantization, unequal error protection and conventional multiple-description coding explain the entire gain.

### Decisive intervention

Train a two-description VQGAN or VAR codec. Change only \(q\), keeping packet marginals fixed.

Compare the best mixture-trained static encoder, the true-profile encoder and the shuffled-profile encoder. Match two \(B\)-bit packets, one feedback bit, encoder FLOPs and decoder evaluations. Allow every decoder to see the actual received mask.

Measure whether the **learned token partitions themselves change**, even after optimizing packet assignment and redundancy.

### Killer baseline and evaluation

- **Cheapest killer:** optimized classical multiple-description vector quantization plus learned generative reconstruction, alongside repetition, MDS and interleaving.
- **Dataset:** controlled [CLEVR](https://arxiv.org/abs/1612.06890) scenes, followed by natural images with instance annotations.
- **Primary metric:** object-position error, exact scene-graph recovery and spatial-relation accuracy.

**Literature boundary.** [Deep multiple-description coding](https://arxiv.org/abs/2001.03851) and [ResiComp](https://arxiv.org/abs/2502.10812) already establish relevant coding mechanisms. The research opportunity is the correlation-driven change in semantic partition geometry under identical marginal reliability.

---

## 2. Which evidence should a generative decoder commit to first?

**Scientific question.** Can two channels produce statistically indistinguishable received latents yet require opposite structural decisions during autoregressive or diffusion-based reconstruction?

### Causal contract

| Requirement | Specification |
|---|---|
| **Who observes what** | Sender uses a fixed standardized latent encoder. Receiver observes noisy latents and a one-bit indicator identifying the better subchannel. |
| **When** | The profile is available at decoding through a charged **one-bit control message per block**. No transmitter CSI or feedback. |
| **AI decision** | Select which evidence anchors the first irreversible scene-layout or depth-order token, then condition subsequent generation on it. |
| **Wrong-decision cost** | A wrong foreground/background or occlusion commitment changes object boundaries and propagates into subsequent generated tokens. |

### Phenomenon and quantitative prediction

Consider two independent standardized latent factors \(X_i\sim\mathcal N(0,1)\), transmitted through normalized AWGN channels:

\[
Y_i=\sqrt{\rho_i}X_i+\sqrt{1-\rho_i}Z_i,
\qquad Z_i\sim\mathcal N(0,1).
\]

| Channel | \(\rho_1\) | \(\rho_2\) |
|---|---:|---:|
| A | 0.99 | 0.01 |
| B | 0.01 | 0.99 |

The physical SNRs are \(99\) and \(1/99\), exchanged between channels. Both mean SNR and total Gaussian channel capacity are identical.

Crucially,

\[
p(Y_1,Y_2\mid A)=p(Y_1,Y_2\mid B)=\mathcal N(0,I).
\]

**No blind channel classifier can outperform chance in this construction.**

Let the structural decision be \(S=\operatorname{sign}(X_1-X_2)\), representing relative object depth. Its Bayes-optimal decision is

\[
\hat S=\operatorname{sign}
\left(\sqrt{\rho_1}Y_1-\sqrt{\rho_2}Y_2\right).
\]

The dominant evidence reverses between channels.

| Decision policy | Structural error ↓ |
|---|---:|
| Actual visible profile | **25.00%** |
| Best blind Bayes policy | 31.56% |
| Shuffled profile | 35.25% |
| Consistently wrong profile | 45.51% |

These values follow from the Gaussian sign-disagreement probability \(\arccos(r)/\pi\).

### Competing explanations

- **H1 — Generative commitment.** Under limited inference compute, identifying reliable evidence before committing scene structure prevents cascading factual errors. Adaptive token ordering has value beyond input calibration.
- **H2 — Ordinary Bayesian weighting.** A Wiener front end supplying posterior means and variances to a fixed generator captures the entire improvement. Adaptive generation is unnecessary.

### Decisive intervention

Swap the two SNRs while holding source, total energy, channel uses and generation budget fixed.

Compare a blind mixture-trained decoder, a profile-conditioned decoder and a shuffled-profile decoder. Then give both adaptive and fixed-order generators **identical calibrated posterior statistics**.

The decisive measurement is whether adaptive commitment order still improves structural correctness at equal inference cost.

### Killer baseline and evaluation

- **Cheapest killer:** analytic posterior calibration followed by fixed-order [VAR](https://arxiv.org/abs/2404.02905) or posterior-mean-conditioned flow reconstruction. Also test a redesigned static encoder with digital protection under the same energy budget.
- **Dataset:** paired synthetic scenes with controlled depth, occlusion and conflicting local appearance cues. Select the queried object pair after transmission to discourage transmitting one precomputed answer.
- **Primary metric:** pairwise depth-order accuracy, occlusion-graph accuracy and downstream errors conditional on an incorrect first token.

**Important limitation.** The analytical separation proves the value of channel information for a fixed representation. It does not establish that a redesigned static encoder cannot remove the advantage. That is a central experimental falsification test.

---

## 3. After a lost reference, should neural video repair identity or preserve motion?

**Scientific question.** Following the same observed reference-frame loss, can opposite temporal correlations make aggressive identity refresh and immediate motion transmission respectively optimal?

### Causal contract

| Requirement | Specification |
|---|---|
| **Who observes what** | Sender observes video frames causally, the channel-profile bit and the previous packet ACK/NACK. Receiver observes received packets and its reconstruction state. |
| **When** | One profile bit before the episode and **one ACK/NACK bit** before the recovery decision. Total reverse communication is two bits. |
| **AI decision** | Spend the current transmission on an identity-bearing neural intra-refresh token or a short-lived motion/event residual. |
| **Wrong-decision cost** | Delayed identity recovery causes persistent track swaps. Delayed motion recovery loses an event that cannot be corrected after playback. |

### Phenomenon and quantitative prediction

Use three transmission opportunities.

- Slot 0 carries an object identity reference.
- Slot 1 is a guaranteed recovery opportunity.
- Slot 2 is an uncertain future repair opportunity.

Let \(E_t=1\) indicate erasure.

| Channel | \(P(E_0=1)\) | \(P(E_2=1)\) | \(P(E_2=1\mid E_0=1)\) |
|---|---:|---:|---:|
| Persistent | 0.5 | 0.5 | 0.9 |
| Alternating | 0.5 | 0.5 | 0.1 |

Both channels have identical per-slot reliability and identical expected delivered bits.

Suppose the reference was lost. The sender now knows two independent binary facts, identity \(R\) and current gesture \(G\). Only one bit fits in the current slot. Gesture must be reconstructed immediately, while identity can be repaired in slot 2.

Use the loss

\[
L=\mathbf1[\hat G\neq G]+2\mathbf1[\hat R\neq R].
\]

If future repair succeeds with probability \(p\),

\[
L_{\text{refresh}}=0.5,\qquad
L_{\text{motion}}=1-p.
\]

| Current decision | Persistent loss | Alternating loss |
|---|---:|---:|
| Identity refresh | **0.5** | 0.5 |
| Motion residual | 0.9 | **0.1** |

The policy flips exactly at \(p=0.5\). Enumerating arbitrary one-bit functions of the two facts also recovers these optima.

Including episodes where the initial reference arrives successfully gives:

| Policy | Expected loss ↓ |
|---|---:|
| Actual visible profile | **0.15** |
| Best static policy with ACK | 0.25 |
| Shuffled profile with ACK | 0.25 |

That is a **40% reduction in expected structural loss** in the miniature problem.

### Competing explanations

- **H1 — Learned state recovery.** Generative video decoders possess persistent, nonlinear identity uncertainty. Predicting which latent state requires correction outperforms age-based refresh.
- **H2 — Classical scheduling.** A rate-distortion dynamic program with reference validity, event deadlines and temporal loss probabilities explains all improvements.

### Decisive intervention

Replay identical videos and identical initial NACK events. Change only the conditional future delivery probability.

Compare the best static ACK-aware codec, the actual-profile adaptive codec and the shuffled-profile codec. Match three \(B\)-bit forward slots, two reverse bits, playback deadlines and decoder compute.

Measure whether the refresh decision reverses **for the same frame, the same lost reference and the same available rate**.

### Killer baseline and evaluation

- **Cheapest killer:** an optimal finite-horizon dynamic program over intra-refresh, residual transmission, retransmission and streaming parity using measured action-distortion curves.
- **Dataset:** [TAP-Vid-Kubric](https://arxiv.org/abs/2211.03726) sequences emphasizing crossings, occlusions and reappearance.
- **Primary metric:** identity-switch count, track recovery time, point-tracking accuracy and deadline-specific event recall.

[GRACE](https://www.usenix.org/conference/nsdi24/presentation/cheng) provides a relevant neural loss-resilient video baseline. [Optimal streaming codes](https://arxiv.org/abs/1801.04241) provide a particularly important classical challenge.

**This is my strongest sequential-AI candidate.** The information arriving after a playback deadline has fundamentally different value from information that repairs a persistent generative state.

---

## 4. Equal mean delay, opposite speculative generation strategies

**Scientific question.** When all semantic packets arrive before playback, can their delay distribution determine whether a speech generator should compute a reusable acoustic prefix or speculate over competing phonetic continuations?

### Causal contract

| Requirement | Specification |
|---|---|
| **Who observes what** | Sender transmits a semantic speech token. Receiver knows the existing speech context, a delay-profile indicator and actual packet arrivals. |
| **When** | One charged profile bit is available before generation starts. The semantic token becomes visible only upon arrival. No feedback. |
| **AI decision** | Allocate early flow-matching or neural-vocoder computation to a reusable shared representation or competing speculative speech branches. |
| **Wrong-decision cost** | Shared computation may leave insufficient serial steps after arrival. Speculation can waste compute and sacrifice attainable acoustic fidelity. |

### Phenomenon and quantitative prediction

Consider two delay laws for a semantic packet.

| Channel | Arrival delay \(D\) | Mean delay | Delivery by tick 3 |
|---|---|---:|---:|
| Variable | \(1\) or \(3\), equally likely | 2 | 100% |
| Deterministic | Always \(2\) | 2 | 100% |

The receiver has exactly three serial compute slots before playback.

Consider a simplified frozen generator with two equiprobable phonetic continuations.

- **Shared-prefix route:** one reusable computation followed by two continuation-specific computations. Correct completion earns utility \(1\).
- **Speculative route:** each continuation requires two computations and earns utility \(0.8\) when correctly completed.
- Incorrect or unfinished continuations earn zero. The received token selects the continuation, so no oracle selection is permitted.

A scheduler can react to actual arrivals after its initial decision.

| First computation | Variable delay | Deterministic delay |
|---|---:|---:|
| Shared prefix | **0.75** | 0.50 |
| Start speculative branch | 0.60 | **0.80** |

With deterministic arrival, the generator can initialize both branches and complete the correct one after receiving the token. With variable delay, early arrival sometimes enables full-quality generation, making the shared prefix preferable.

Exhaustive causal scheduling gives:

| Policy | Expected utility ↑ |
|---|---:|
| Actual visible profile | **0.7750** |
| Best static arrival-reactive scheduler | 0.7000 |
| Shuffled profile | 0.6625 |

**Every packet arrives on time.** The loss arises entirely from the interaction between information arrival and the computation graph.

### Competing explanations

- **H1 — Generative computation structure.** Channel-aware training can produce reusable intermediate states and branching points whose placement depends on arrival-time uncertainty.
- **H2 — Ordinary scheduling.** A fixed generator with an optimal deadline-aware scheduler, cached states and early exits achieves the same result.

### Decisive intervention

Change only the delay distribution. Keep the semantic payload, playback deadline, model capacity, peak parallelism, cache allowance and total FLOPs identical.

Compare the best static arrival-reactive scheduler, true-profile scheduler and shuffled-profile scheduler. Then compare a learned adaptive computation graph against an optimized scheduler operating on a fixed graph.

### Killer baseline and evaluation

- **Cheapest killer:** exact dynamic programming over cached prefixes, speculative branches and early exit, plus a distilled single-pass decoder.
- **Dataset:** controlled minimal-pair speech recordings with speaker and prosodic annotations, supplemented by [Speech Commands](https://arxiv.org/abs/1804.03209).
- **Primary metric:** deadline-conditioned word accuracy, phoneme substitutions, speaker-verification accuracy and reference-aligned pitch error.

[DiffSoundStream](https://arxiv.org/abs/2506.22362) and [PredGen](https://arxiv.org/abs/2506.15556) provide adjacent starting points for generative audio decoding and input-time speculation.

The miniature model assumes a particular computation dependency graph. Establishing that such dependencies emerge in practical neural speech generators is the research challenge.

---

## Comparative assessment

| Criterion | 1. Token geometry | 2. Scene ordering | 3. Video recovery | 4. Speculative speech |
|---|---|---|---|---|
| Analytical inversion | Strong | Strong | Strong | Strong |
| Resistance to simple blind decoding | High | **Provable for fixed encoder** | High | High |
| Resistance to ordinary FEC | Medium | Medium | High | **Very high** |
| Risk of classical explanation | High | High | Medium | Medium |
| Generative AI research depth | High | High | **Very high** | **Very high** |
| Experimental accessibility | High | High | Medium | Medium |

### Recommended priorities

**First choice — Proposal 3.** It combines causal feedback, persistent generative state, neural video coding and an easily explained decision reversal. The miniature problem also establishes a substantial gap against an ACK-aware static policy.

**Most original direction — Proposal 4.** It isolates a channel effect that survives perfect eventual packet delivery. Its central research object is the architecture and scheduling of generative inference itself.

**Best theoretical entry point — Proposal 2.** The identical observation distributions eliminate a particularly troublesome objection about implicit blind channel inference.

Across all four, I would require two separate experimental victories before claiming a channel-adaptive AI contribution:

1. **Information value:** true-profile adaptation beats both the strongest static policy and shuffled-profile control under identical resource accounting.
2. **AI-specific value:** learned representation or inference adaptation beats a profile-aware classical optimizer with access to the same causal information.

The first establishes that average reliability is insufficient. The second establishes why the problem deserves an AI research program.