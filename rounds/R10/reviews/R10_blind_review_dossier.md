# Round 10 Anonymized Blind Adversarial Review Dossier (`R10-REV`)

## Reviewer Instructions & Hostile Evaluation Mandate

You are the **independent blind adversarial reviewer** for Round 10 (Cross-Domain Non-Comm Mechanism Transfer).
You are given **7 strictly anonymized candidates (`Blind-1` through `Blind-7`)** with all author identities, panel labels, and initial rankings removed.

### Mandatory Hostile Review Protocol
1. **Verify EVERY quantitative claim in Python right now** (you have read-only workspace access and local Python at `$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python`; write any temp scripts only in memory via `python -c` or stdin, NEVER write to `/tmp` because `/` is 100% full!). Check every equation, finite enumeration, upper bound, threshold, and alternative equal-resource classical coding/control baseline.
2. **Enforce All Nine Empirical Strong-Baseline Laws Learned Previously**:
   - **Equal-Bit Classical Coding Law**: Always test equal-rate universal source compression + FEC, non-systematic linear codes, MDS/LRC codes, or Polar/block precoding at the *exact* same channel uses and causality constraints.
   - **Zero-Pilot / Causal Information Accounting**: Charge ALL pilots, headers, feedback bits, codebook indices, and causal latencies strictly. Check whether receiver-side causal observation or source correlation already identifies the unknown parameter without the proposed mechanism.
   - **Continuous/Graded Loss & Finite-Scale Reality Check**: Check whether a sharp binary/1-bit threshold survives realistic continuous/graded losses, finite horizon saturation, noisy observations, or real benchmarks (not only fragile 4-state toys).
   - **Trivial / Classical Absorption Check**: Distinguish genuine scientific mechanisms (where BOTH positive and negative experimental outcomes cleanly discriminate competing hypotheses H1 vs H2) from textbook restatements of classical coding, control, group testing, or dynamic programming.
3. **Strict Selection Discipline**:
   - Score each candidate out of 40 (`Mechanism Sharpness /10`, `Resilience vs Equal-Resource Classical Baselines /10`, `Genuine Novelty vs 2024-2026 Literature /10`, `Feasible Decisive Phase-4 Verification /10`).
   - Advance **AT MOST 3** candidates — **and advancing 0, 1, or 2 is explicitly encouraged** if fewer survive hostile mathematical verification. Do NOT pad slots.
   - For EVERY candidate you recommend advancing, write **exact, non-negotiable, quantitative pre-registered Phase-4 PASS/KILL gates** (exact datasets/benchmarks, exact equal-resource baselines including the *most lethal* classical baseline you discovered during review, exact paired statistical units, and exact falsification criteria).
   - State clearly if ANY candidate should be **KILLED IMMEDIATELY** (due to mathematical error, trivial classical dominance, or severe literature overlap) vs **DEFERRED** vs **ADVANCE**.

---

## Candidate `Blind-1`: Provenance-Aware Sub-MDS Erasure Coding for Executable SQL Witnesses

- **Layer**: L1+L2 (Source-side database provenance + erasure-channel packet placement)
- **Imported Mechanism**: Database provenance semirings (Green, Karvounarakis & Tannen, PODS 2007) + witness hypergraphs + sub-MDS degraded-read erasure coding.
- **Core Scientific Question**: Can database provenance guide how systematic and XOR parity symbols are distributed across packets so that executable SQL join witnesses remain recoverable *below* the full-reconstruction MDS threshold, while strictly preserving the exact full-database MDS recovery guarantee?
- **Exact Construction & Quantitative Prediction**:
  - 6 independent binary tuple payloads $x_0,\dots,x_5$. Receiver later requests either query $Q_0$ (valid witnesses: $(0,1),(2,3),(4,5)$) or $Q_1$ (valid witnesses: $(1,2),(3,4),(5,0)$), needing both payloads of at least one valid witness.
  - 4 packets, 2 bits each (8 forward bits total, 0 feedback).
  - **Requirement 1**: Any 3 packets MUST recover all 6 tuples (full 3-of-4 MDS guarantee).
  - **Requirement 2**: With 2 surviving packets, maximize guaranteed witness coverage across all $2\binom{4}{2}=12$ query-survivor combinations.
  - **Claimed Systematic MDS Ceiling**: Any systematic 3-data + 1-parity layout yields at most $\frac{3(2)+3(1)}{12} = \frac{9}{12} = 75\%$.
  - **Proposed Rotated-Parity Provenance Construction**:
    - $P_0 = (x_4, x_5)$, $P_1 = (x_3, x_0\oplus x_1\oplus x_4)$, $P_2 = (x_1, x_2)$, $P_3 = (x_0, x_2\oplus x_3\oplus x_5)$.
    - Claimed: Every 3 packets recover all 6 tuples; at 2 surviving packets, witness coverage is **$10/12 = 83.33\%$** (`01,02,03,12,23` satisfy both $Q_0,Q_1$; only `13` fails both), matching an exhaustive combinatorial upper bound over $7^6 = 117,649$ assignments!
    - Averaging all $6!$ tuple permutations on the *same* rotated-parity structure yields only $60\%$ coverage.
- **Causal Contract**: Encoder knows database and query workload distribution; actual query arrives after transmission. Receiver outputs a verified witness or incurs unit deadline-miss cost (no hallucination).
- **Competing Explanations**:
  - **H1**: Joint provenance-hypergraph alignment of tuple and parity placement determines sub-MDS query executability.
  - **H2**: Ordinary degraded-read storage placement (e.g., Shen et al. SRDS'16), workload-independent parity rotation, or single-tuple popularity ranking captures the entire gain.
- **Decisive Intervention**: Hold rotated parity architecture, 8 bits, 0 feedback, XOR count, and decoder cost fixed; permute only the provenance hypergraph assignment (or compare workloads with identical per-tuple marginal popularity but different join hypergraphs).
- **Ideal Public Benchmark**: Join Order Benchmark (JOB / IMDb) or real multi-table SQL join workloads (e.g., Spider/BIRD/SQLite relational schemas) with held-out query templates; primary metric $\Pr[\text{verified join witness available before deadline}]$ while enforcing 100% MDS full recovery.
- **Verified Literature Note**: Zero 2024–2026 arXiv hits for SQL provenance erasure coding; closest classical literature is Shen et al. SRDS'16 degraded-read placement, locally recoverable codes (LRC), and partial-MDS (PMDS) storage codes.

---

## Candidate `Blind-2`: Interventional Semantic Coding for Joint Source-Novelty & Channel-Corruption Identifiability

- **Layer**: L1+L2 (Source-side rate-preserving interventional encoding + receiver-side causal environment adaptation)
- **Imported Mechanism**: Causal identifiability / experimental intervention theory.
- **Core Scientific Question**: Can a transmitter apply a rate-preserving invertible transform to a prefix of semantic symbols — using **zero pilot symbols and zero extra bits** — so that a receiver facing unknown simultaneous shifts in rare-event prevalence $p$ and channel bit-flip rate $q$ can algebraically separate genuine novelty from channel corruption?
- **Exact Construction & Quantitative Prediction**:
  - Binary source facts $S_i \stackrel{\text{iid}}{\sim} \operatorname{Bern}(p)$, BSC channel $Y_i = S_i \oplus N_i$, $N_i \stackrel{\text{iid}}{\sim} \operatorname{Bern}(q)$, both $p, q$ unknown.
  - Observational non-identifiability: $P(Y_i=1) = p+q-2pq$ is symmetric in $(p,q)$. Environment A $(p=0.020, q=0.125)$ and Environment B $(p=0.125, q=0.020)$ yield identical $P(Y_i=1)=0.140$ for ANY length of uncoded transmission, yet opposite optimal posteriors $P(S=1\mid Y=1)=0.125$ vs $0.875$.
  - **Proposed Zero-Pilot Rate-1 Prefix Intervention**: On a prefix of pairs, replace $(S_1, S_2)$ with $(S_1, S_1\oplus S_2)$ (still exactly 2 channel uses!). Then $a = \mathbb{E}[(-1)^{Z_1}] = (1-2p)(1-2q)$ and $b = \mathbb{E}[(-1)^{Z_2}] = (1-2p)^2(1-2q)$, giving exact closed-form identifiability:
    $$p = \frac{1 - b/a}{2}, \qquad q = \frac{1 - a^2/b}{2}.$$
  - **Claimed Exact Numerical Result (256 channel uses = 64 transformed pairs + 128 plain suffix symbols, 50/50 prior over Env A & B)**:
    - Passive Bayesian receiver (uncoded 256): **7.25%** per-fact error.
    - Optimized fixed pilot count + uncoded data (charging lost source symbols): **3.48%** per-fact error.
    - Interventional prefix (64 pairs) + Bayesian joint decoding: **2.59%** per-fact error.
    - Environment-known oracle (uncoded 256): **2.00%** per-fact error.
- **Causal Contract**: Transmitter observes clean $S_i$ and shared schedule, NOT deployment environment $(p,q)$. Receiver observes noisy channel outputs and schedule, decides how to weight likelihood vs prior on the unchanged suffix.
- **Competing Explanations**:
  - **H1**: Rate-1 interventional encoding exposes channel-vs-source asymmetry without pilot rate squeeze, transferring environment knowledge to the unchanged suffix.
  - **H2**: It is merely a weak channel/source code whose suffix-identification AND overall factual error are dominated by equal-rate **universal lossless source compression (e.g., adaptive arithmetic/enumerative coding) + FEC**, standard rate-1 Polar/convolutional precoding, or natural source correlations that already identify $q$.
- **Decisive Intervention**: Change ONLY prefix encoding (plain vs $(S_1, S_1\oplus S_2)$ vs equal-rate classical coding/pilots) while evaluating BOTH total 256-bit factual error AND adaptation accuracy on the **identical unchanged suffix** (plus negative control where environment resamples between prefix and suffix).
- **Verified Literature Note**: Full-text verification of `2612.05427v2` (Dec 4, 2026, *Causal Semantic Communications via Constructive Abstractions*) confirmed zero overlap (that paper assumes known channel SNR and learns linear SCM abstractions); classical precedents include Weissman et al. universal denoising (`cs/0504060`) and Liu et al. ICML'23 label-noise identifiability. **Hostile reviewer MUST explicitly test equal-rate source compression + FEC and rate-1 block/Polar transforms!**

---

## Candidate `Blind-3`: Communicate What the Robot Cannot Discover (Dual Control & Active Embodied Probing)

- **Layer**: L1+L2 (Source-side variable selection + latency-adaptive receiver active probing)
- **Imported Mechanism**: Dual control & active physical system identification.
- **Core Scientific Question**: Should a remote semantic encoder deliberately **withhold** a much costlier hidden physical variable when packet arrival latency is sufficiently likely to leave the receiving robot enough time to discover that variable via a cheap local physical probe?
- **Exact Construction & Quantitative Prediction**:
  - Two independent binary hidden variables: $G$ (grasp geometry, NOT locally discoverable, error cost `1`) and $M$ (material/contact mode, locally discoverable via tactile probe costing `0.2`, error cost `4`).
  - 1 forward bit, 0 feedback. Packet arrives early enough to probe with probability $p$ (known to sender; realization observed by receiver on arrival).
  - Terminal cost: $L = \mathbf{1}[\hat G \neq G] + 4\mathbf{1}[\hat M \neq M] + 0.2\mathbf{1}[\text{probe}]$.
  - Strategy 1 (Send $M$): $J_M = 0.5$.
  - Strategy 2 (Send $G$; probe $M$ if early, else guess $M$): $J_G = 0.2p + 2(1-p)$.
  - Exact crossover: $J_G < J_M \iff p > 5/6 \approx 0.8333$. Exhaustive check over all 7 nontrivial 1-bit partitions of $\{0,1\}^2$ claimed to yield no better lower envelope.
  - **Surprising prediction**: Above $p > 5/6$, optimal 1-bit encoder discards the variable with **4× higher error cost** purely because it is physically discoverable by the receiver!
- **Competing Explanations**:
  - **H1**: Semantic value is conditional on the receiver's future active physical sensing budget and latency distribution.
  - **H2**: Static task-importance weighting or passive Bayesian uncertainty suffices; OR the effect collapses to textbook 2-stage POMDP/Value-of-Information (VoI) once noisy probes, continuous state, or correlated variables are introduced.
- **Decisive Intervention**: Sweep only early-arrival probability $p$ across $5/6$ (holding 1 bit, 0 feedback, scene distribution, probe cost/noise fixed), measuring transmitted mutual information $I(m;G)$ vs $I(m;M)$ and realized task cost; negative control disables tactile sensing (reversal must vanish).
- **Verified Literature Note**: Full-text verification of `2605.22988v1` (May 2026, *Active Sensing Subserves Task-Level Control*) and `2509.11467v4` (*DCEE*) confirmed neither couples active sensing with rate-constrained semantic communication.

---

## Candidate `Blind-4`: Topological Nucleation in Iterative Generative Decoding (Allen-Cahn Curvature Law)

- **Layer**: L1 (Statistical physics of discrete/continuous generative decoding over erased observations)
- **Imported Mechanism**: Allen-Cahn phase-field dynamics, nucleation theory, and curve-shortening flow.
- **Core Scientific Question**: During iterative generative decoding under weak/erased channel evidence, does a learned generative receiver destroy or preserve foreground objects according to a quantitative signed-curvature / Euler-characteristic law $\dot A = v_0 P - 2\pi D_{\text{eff}}\chi$ that predicts opposite survival behavior for geometries with **identical area and identical perimeter**?
- **Exact Construction & Quantitative Prediction**:
  - Sharp-interface limit of Allen-Cahn PDE $\partial_t m = D\nabla^2 m + \lambda(m - m^3) + h(x)$ gives boundary velocity $v_n = v_0 - D_{\text{eff}}\kappa$, critical disk radius $R_c = D_{\text{eff}}/v_0$, and exact planar area-rate law:
    $$\frac{dA}{dt} = v_0 P - 2\pi D_{\text{eff}}\chi,$$
    where $A$ is area, $P$ perimeter, and $\chi = (\text{\#components}) - (\text{\#holes})$ is the Euler characteristic.
  - **Decisive Matched-Geometry Pair**:
    - Configuration 1: Two disjoint disks of radius $r$ $\implies A = 2\pi r^2$, $P = 4\pi r$, $\chi = 2$.
    - Configuration 2: One annulus with radii $(1.5r, 0.5r)$ $\implies A = 2\pi r^2$, $P = 4\pi r$, $\chi = 0$.
    - **Predicted initial area-loss difference**: $\dot A_{\text{disks}} - \dot A_{\text{annulus}} = -4\pi D_{\text{eff}}$, **independent of $r$** in the continuum regime!
- **Competing Explanations**:
  - **H1**: Learned iterative generative decoders exhibit an effective interfacial surface tension whose calibrated $(v_0, D_{\text{eff}})$ from flat interfaces + single disks predicts unseen topological shapes (annuli, multi-hole regions, handwritten characters with loops).
  - **H2**: Ordinary classical smoothing + thresholding, Potts MAP, or **Merriman–Bence–Osher (MBO) threshold dynamics** (which itself implements mean-curvature flow!) predicts the exact same trajectories and factual errors, leaving no generative-specific mechanism.
- **Decisive Intervention**: Train a small discrete/continuous diffusion decoder on binary shapes; calibrate $(v_0, D_{\text{eff}})$ ONLY on flat walls and single disks; freeze parameters and predict zero-shot trajectories on equal-area, equal-perimeter two-disks vs annulus and unseen multi-hole shapes (and real NIST SD19 / EMNIST digits with loops), directly competing against calibrated MBO threshold dynamics, Gaussian smoothing+threshold, and Potts MAP.
- **Verified Literature Note**: Full-text verification of `2612.26027v1` (Dec 2026) confirmed diffusion phase-transition papers study global mean-field magnetization symmetry breaking, not spatially resolved 2D Euler-characteristic curvature motion.

---

## Candidate `Blind-5`: Burst-Sensitive Protection of Unstable World-Model Latents (Markov Jump Lyapunov Assignment)

- **Layer**: L2 (Channel-adaptive latent routing across bursty vs i.i.d. subchannels)
- **Imported Mechanism**: Mean-square Lyapunov stability of Markov jump linear systems ($\lambda_i = a_i^2 \rho(DP)$) and anytime reliability.
- **Core Scientific Question**: When two parallel subchannels differ in temporal loss correlation, should a world-model encoder assign its fastest-diverging unstable latent to the subchannel with **strictly worse average packet loss** because that subchannel has shorter loss bursts?
- **Exact Construction & Quantitative Prediction**:
  - Two independent error-width modes $e_{i,t+1} = a_i 2^{-\gamma_{i,t}} e_{i,t}$ with $a_1 = 1.3$ (fast) and $a_2 = 1.05$ (slow).
  - Two parallel 1-bit channels (+ 2 delayed ACK bits/step):
    - Channel A: **10% stationary erasure**, Markov burst persistence $q = \Pr(E_{t+1}\mid E_t)$, $r = 0.1(1-q)/0.9$.
    - Channel B: **20% stationary erasure**, i.i.d.
  - With $D = \operatorname{diag}(1/4, 1)$, second-moment growth factor is $\lambda_i = a_i^2 \rho(DP)$.
  - For Channel B, $\rho(DP_B) = 0.4$. For Channel A at $q = 0.8$, $\rho(DP_A) \approx 0.802$.
  - **Predicted Assignment Reversal**:
    - Naive avg-loss assignment (Fast $\to$ A, Slow $\to$ B): $\lambda_1 = 1.355$ (**UNSTABLE**), $\lambda_2 = 0.441$.
    - Reversed burst-aware assignment (Fast $\to$ B [20% loss!], Slow $\to$ A [10% loss!]): $\lambda_1 = 0.676$, $\lambda_2 = 0.884$ (**BOTH STABLE**).
    - Exact instability crossing for Fast $\to$ A occurs at $q^* \approx 0.5777$ while keeping marginal erasure fixed at 10%.
- **Competing Explanations**:
  - **H1**: Multiplicative latent instability interacts with channel burst persistence, flipping optimal subchannel assignment relative to mean reliability and single-step MSE.
  - **H2**: Classical dynamic belief-state scheduling (using the same 2 ACK bits/step to route whichever mode currently has larger uncertainty or higher 1-step expected MSE onto whichever channel currently has lower conditional next-step erasure probability!) or short-block repetition completely absorbs the static assignment reversal.
- **Decisive Intervention**: Sweep only burst persistence $q$ at fixed 10% marginal loss on Channel A, comparing static naive, static burst-aware, **1-step myopic conditional-MSE scheduler using ACKs**, and **exact belief-state DP scheduler** on identical channel traces (both idealized 2D linear dynamics and realistic nonlinear bounded CartPole / dynamical system).
- **Verified Literature Note**: Full-text verification of `2612.26515v1` (Dec 2026) confirmed zero Markov-burst treatment; `2612.10735v1` studies MJS MPC without latent subchannel assignment. **Hostile reviewer MUST check if dynamic ACK-conditioned switching (which uses the exact same 2 ACK bits already budgeted!) dominates static assignment or even stabilizes BOTH assignments!**

---

## Candidate `Blind-6`: Weakest-Precondition Feedback for Multi-Turn Tool Agents

- **Layer**: L2 (Semantic feedback synthesis from executable postconditions)
- **Imported Mechanism**: Dijkstra's weakest preconditions / predicate transformers + interactive repair coding.
- **Core Scientific Question**: In a multi-turn tool-calling agent where early tool outputs suffer erasures before a later tool output and private workflow branch materialize, can a 1-bit feedback policy conditioned jointly on surviving erasures and downstream predicate requirements strictly beat both optimal ACK feedback and optimal branch-only feedback?
- **Exact Construction & Quantitative Prediction**:
  - Independent uniform bits $X, Y, Z$.
  - **Turn 1**: Two early tools emit $X$ and $Y$ independently; exactly 1 survives ($M \in \{X, Y\}$ uniformly).
  - **Turn 2**: Later tool produces $Z$ at sender (sender now has $X, Y, Z$). Receiver privately learns workflow branch $(A, B) \in \{0,1\}^2$ and must compute decision $D = Z \oplus AX \oplus BY$.
  - Receiver sends **1 feedback bit**; sender returns **1 reliable repair bit** from two functions $R_0 = Z$, $R_1 = X \oplus Y \oplus Z$.
  - **Proposed Policy**: If $X$ survived, feed back $B$ and compute $R_B \oplus (A\oplus B)X = D$; if $Y$ survived, feed back $A$ and compute $R_A \oplus (A\oplus B)Y = D$ $\implies$ **0% error**.
  - **Claimed Exhaustive Minima over all $256^2 = 65,536$ repair-function pairs**:
    - ACK-only $F(M)$: **25%** min error.
    - Branch-only $F(A,B)$: **12.5%** min error.
    - Joint weakest-precondition $F(M, A, B)$: **0%** error.
- **Known Caveat**: If Turn-1 sender already possesses both $X, Y$ and can pre-code $X\oplus Y$ in both Turn-1 packets, branch-only feedback achieves 0% error. The separation strictly requires causal Turn-1 independence (distributed/online tool emission).
- **Competing Explanations**:
  - **H1**: Backward predicate simplification defines the optimal feedback equivalence partition jointly over partial channel history and future control flow.
  - **H2**: It is a special case of **generalized index coding / two-round interactive function computation**; real multi-turn agent benchmarks (e.g., τ²-bench `2506.07982v2` or BFCL) rarely exhibit XOR-like linear predicate cancellation across independently emitted early tool outputs.
- **Decisive Intervention**: Hold Turn-1 emissions, 1 reverse bit, 1 forward repair bit, and channel masks fixed; vary only feedback dependency $F(M)$ vs $F(A,B)$ vs $F(M,A,B)$ and test on real multi-turn tool-execution dependency graphs with objective final-state verification.

---

## Candidate `Blind-7`: Third-Symbol Catastrophe in Asymmetric Audiovisual Communication (McGurk Bayesian Causal Inference)

- **Layer**: L1+L2 (Multimodal prior/evidence conflict & event-binding bit allocation)
- **Imported Mechanism**: McGurk audiovisual fusion & Bayesian causal inference (BCI; Magnotti & Beauchamp, 2017).
- **Core Scientific Question**: Under mismatched/asynchronous audiovisual transmission, can changing ONLY the probability distribution over *non-winning* visual categories — holding auditory posterior, visual winner, visual entropy, AND the pairwise likelihood ratio strictly fixed — flip a generative receiver from the true auditory symbol `/ba/` to a hallucinated third symbol `/da/` ($\hat Y \notin \{Y_A, Y_V\}$)?
- **Exact Construction & Quantitative Prediction**:
  - 4 phonetic categories `(/ba/, /da/, /ga/, other)`. Auditory posterior $a = (0.72, 0.26, 0.01, 0.01)$.
  - BCI auditory-source decoding score under common-cause prior $\pi$: $s_y = a_y[(1-\pi) + \pi K v_y]$, threshold $\pi^* = \frac{a_b - a_d}{a_b - a_d + K(a_d v_d - a_b v_b)}$.
  - Two visual posteriors:
    - $V_1 = (0.05, 0.25, 0.69, 0.01)$ $\implies \pi_1^* = 0.799$.
    - $V_2 = (0.01, 0.05, 0.69, 0.25)$ $\implies \pi_2^* = 0.952$.
  - Both $V_1, V_2$ have **identical entropy**, **identical max confidence (0.69)**, **identical winner (`/ga/`)**, and **identical `/da/`-to-`/ba/` ratio (5:1)**!
  - Yet at $\pi = 0.9$, BCI decodes $V_1 \to$ `/da/` (hallucinated third symbol!) and $V_2 \to$ `/ba/` (true audio), whereas calibrated log-linear pooling $a_y^\alpha v_y^\beta$ predicts identical `/da/` vs `/ba/` odds on $V_1$ and $V_2$!
- **Competing Explanations**:
  - **H1**: Common-cause inference depends on absolute cross-modal compatibility $a^\top v$, creating a sharp hallucination region controllable via event-binding bits.
  - **H2**: An inexpensive logistic classifier using unimodal scores + $a^\top v$ trivially predicts and suppresses the error; OR real pretrained audiovisual models (e.g., AV-HuBERT in `2601.15869v1`) behave rigidly rather than following BCI tail sensitivity; AND `2609.36441v1` (Sep 2026) already deployed plug-and-play BCI common-cause gating on frozen audiovisual models!
- **Decisive Intervention**: Hold auditory packet, visual winner, visual entropy, pairwise ratio, and forward bit budget fixed; reallocate non-winning visual mass and test both synthetic BCI vs log-linear pooling AND real audiovisual speech mismatches (GRID / Beauchamp stimuli) against logistic $a^\top v$ gating.
