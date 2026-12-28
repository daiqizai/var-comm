# Round 11 Anonymized Blind Adversarial Review Dossier (`R11-REV`)

## Reviewer Instructions & Hostile Evaluation Mandate

You are the **independent blind adversarial reviewer** for Round 11 (Cycle 3, Round 3: Overturning Common Intuitions & Finding Real Counterexamples).
You are given **7 strictly anonymized candidates (`Blind-1` through `Blind-7`)** with all author identities, panel labels, and rankings removed.

### Mandatory Hostile Review Protocol
1. **Independently Verify EVERY Equation & Bound in Python Right Now**:
   - Local Python: `$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python`.
   - Execute scripts strictly in memory (`python -c` or stdin) — NEVER write to `/tmp` (root `/` is 100% full!).
   - Verify EVERY reported number, DP/exhaustive bound, threshold, and competing baseline!
2. **Apply Full Strong-Baseline & Scientific-Significance Scrutiny**:
   - **Check Classical Coding, Optimal Transport, & Decision-Theory Absorption**:
     - Is the phenomenon merely a well-known theorem in disguise (e.g., textbook COVQ/JSCC over Gilbert-Elliott channels, textbook Blau-Michaeli / Theis-Wagner / Freirich RDP optimal stochastic coupling, textbook Jensen's inequality on concave risk in received bits, textbook covering/existential coding, or a recent 2026 preprint like `2612.37904v1`)?
     - Even if the finite mathematical construction is 100% correct, **does it translate into a genuine, non-trivial, falsifiable scientific phenomenon on real data or learned neural/generative models — OR is it an engineered 4-to-12-state corner case whose effect vanishes or gets crushed by an obvious classical baseline at realistic scale?**
   - **Check Hidden Costs, Realistic Scaling, & Graded Losses**:
     - Charge ALL bits, headers, codebook indices, metadata, encoder search complexity, and compute fairly.
     - Test perturbations (noise, prior imbalance, non-uniform weights, realistic multi-dimensional/multi-block scaling, cross-symbol coding where applicable).
   - **Distinguish Toy Correctness from Research-Program Worthiness**:
     - Remember our core goal: find **1–2 scientific questions a researcher can explain clearly in 3 minutes and work on deeply for 1–2 years**, grounded in AI/generative semantic communication + channel-adaptive AI decisions, where **BOTH positive and negative Phase-4 empirical outcomes teach something real and decisive!**
3. **Strict Selection Discipline (NO Slot Padding!)**:
   - Score each candidate out of 40 (`Mechanism Sharpness /10`, `Resilience vs Equal-Resource Classical Baselines /10`, `Genuine Novelty vs 2024–2026 Literature /10`, `Realistic Phase-4 Feasibility & Empirical Discriminating Power /10`).
   - Advance **AT MOST 3** candidates — advancing **0, 1, or 2** is strictly encouraged if fewer survive hostile scrutiny. (In Round 10, advancing 0/7 was the right call; never lower gates!)
   - For EVERY candidate you recommend **ADVANCE**, write **exact, non-negotiable, quantitative pre-registered Phase-4 PASS/KILL gates** (exact public dataset/benchmark, exact equal-resource baselines including the *most lethal* classical baseline you construct, exact independent statistical unit, exact effect-size + 95% CI thresholds, and explicit negative controls).

---

## Candidate `Blind-1`: Globally Optimal Higher-Rate Vector Quantization Annihilates Relational Semantics

- **Layer**: L1 (Source-side VQ / VQGAN codebook geometry)
- **Overturned Intuition**: Increasing codebook size $K$ (more bits) under globally optimal Euclidean vector quantization can dramatically lower reconstruction distortion while strictly destroying relational semantic information preserved by EVERY lower-rate optimum.
- **Exact Construction & Claimed Python-Verified Result**:
  - 12 equiprobable 5D vectors $X = (a e_Y, b)$, where $Y\in\{0,1,2,3\}$ is the max-bar winner, $e_Y$ is 4D one-hot, and $(a,b)\in\{(2,0),(6,3),(6,-3)\}$ ($b$ is a high-variance visual styling nuisance).
  - Globally optimal $K$-entry Euclidean VQ $D_K = \min_Q \mathbb{E}\|X - \mathbb{E}[X\mid Q(X)]\|^2$ with exact Bayes posterior Brier score $R_K = \mathbb{E}[1 - \sum_y P(Y=y\mid Q(X))^2]$:
    - $K=4$ (2 bits): $D_4 = 86/9 = 9.5556$, **$R_4 = 0$** (unique optimum groups by winner $Y$).
    - $K=8$ (3 bits): $D_8 = 5/2 = 2.5000$ (**-73.8% distortion**), yet **all 4 globally optimal 8-entry partitions** merge the 4 low-contrast vectors $(2e_Y, 0)$ into one centroid, raising Brier to **$R_8 = 0.25$** (accuracy drops `100% -> 75%`)! Deterioration persists for $K\in\{5,6,7,8,9\}$.
  - Claimed universal rational subset-DP frontier over ALL 8-entry encoders: $D + \frac{20}{3}R \ge \frac{25}{6}$ (so even allowing +10% distortion $D\le 2.75$, $R\ge 0.2125$; perfect semantics $R=0$ forces $D \ge 4.1667$).
  - Survives additive Gaussian noise $\sigma=0.4$ per coordinate ($R_4 \le 0.00123$ vs $R_8 \ge 0.2401$).
- **Decisive Intervention**: At equal 3 bits, compare globally optimal unconstrained 8-entry VQ (`D=2.5, R=0.25`) vs nested 2-bit base + 1-bit refinement (`D=4.1667, R=0`).
- **Proposed Public Benchmark**: Real visual chart/tabular/relational datasets (e.g., FigureQA / ChartQA / real image embeddings with ground-truth bar-ranking or relational labels) with matched VQ/k-means tokenizers across $K$.
- **Hostile Questions to Check**:
  1. Verify the exact subset DP, frontier $D + \frac{20}{3}R \ge \frac{25}{6}$, and Gaussian noise claim.
  2. Is this just a trivial scaling of nuisance dimension $b$ relative to signal $a$ (well-known k-means nuisance domination), OR does a genuinely surprising, measurable non-monotonicity occur in real learned visual latents (DINOv2/CLIP/VQGAN/PCA) without artificially inflating a nuisance axis?
  3. Can simple **whitening / variance normalization / PCA** or **task-weighted k-means / nested RVQ** trivially kill the practical claim?

---

## Candidate `Blind-2`: Bursts Reward Finer Semantic Representations (Matched Delivery & Capacity Cardinality Reversal)

- **Layer**: L2 (Zero-feedback channel-adaptive representation cardinality)
- **Overturned Intuition**: Increasing channel erasure burstiness should favor coarser quantization and more redundancy; instead, at **identical 50% delivery probability and identical 0.5 bits/use capacity** (0 feedback, 0 pilots), stronger burstiness makes a **finer, injective 6-codeword representation** globally optimal while i.i.d. erasures deliberately merge classes into **4 codewords**.
- **Exact Construction & Claimed Python-Verified Result**:
  - Uniform scalar $X \in \{0,1,2,3,4,5\}$, deterministic 3-bit encoder $f: X \to \{0,1\}^3$, exact Bayes posterior mean receiver, bounded loss $L(X,\hat X) = (X-\hat X)^2/25 \in [0,1]$.
  - Markov erasure channel with stationary delivery $1/2$ and persistence $P(S_{t+1}=S_t)=(1+\rho)/2$: i.i.d. ($\rho=0$) vs bursty ($\rho=0.9$). Both have `0.5` delivery, `0.5 bits/use` capacity, `1.5` expected received bits.
  - Exhaustive search over all $8^5 = 32,768$ deterministic encoders:
    - i.i.d. ($\rho=0$): **EVERY optimum uses 4 codewords** (`loss = 0.033333` vs `0.045000` for 6 codewords).
    - Bursty ($\rho=0.9$): **EVERY optimum uses all 6 codewords** (`loss = 0.055703` vs `0.057349` for 4 codewords).
    - Cross-eval: wrong encoder costs `+0.011944` on i.i.d. and `+0.002156` on bursty; best fixed encoder across 50/50 mixture = `0.045596` vs adaptive = `0.044518`.
  - Discriminating intervention: randomly permute the 3 bit positions within each burst mask (preserving delivery-count histogram `{0,1,2,3}` while removing temporal privilege): 6 codewords STILL beats 4 (`0.056600` vs `0.057983`), supporting irrecoverable-quantization (H2) over temporal placement (H1).
- **Proposed Public Benchmark**: DeepMind dSprites (6 scale levels) or real ordered visual/sensor attributes with learned channel-adaptive encoders trained under i.i.d. vs Markov burst erasures.
- **Hostile Questions to Check**:
  1. Independently verify the $8^5 = 32,768$ exhaustive search and symmetrized-burst result!
  2. Look at the **tiny absolute adaptation gain**: `0.045596` vs `0.044518` (`-0.001078` absolute, `-2.36%` relative!) and `0.057349` vs `0.055703` on bursty! Does this scale up at larger block lengths / higher dimensions / continuous Gaussian sources — OR is it a tiny 3-bit finite-blocklength COVQ artifact already explained by classical Channel-Optimized Vector Quantization (Farvardin/Vaishampayan/Alajaji) and disappearing with interleaving or longer blocks?

---

## Candidate `Blind-3`: Capacity-Matched Erasures Trigger Extreme Generation (Defeating Exact Posterior Sampling Under RDP)

- **Layer**: L1+L2 (Generative Rate-Distortion-Perception + Channel Structure)
- **Overturned Intuition**: (1) Matching channel capacity should leave little reason to restructure a generator's conditioning policy; (2) A zero-TV (perfectly realistic) generative receiver should sample from the exact conditional posterior $P(X\mid Y)$.
- **Exact Construction & Claimed Python-Verified Result**:
  - 4-level semantic attribute $X \in \{-1, -0.5, 0.5, 1\}$ with prior $P_X = (1/8, 3/8, 3/8, 1/8)$.
  - 1 forward bit, 0 feedback, 0 pilots. Joint bounded distortion + population-distribution objective:
    $$D = \mathbb{E}\left[\frac{(X-Y)^2}{4}\right], \qquad J = \frac{D + 2\,\mathrm{TV}(P_Y, P_X)}{3} \in [0, 1].$$
  - Two **EXACT capacity-matched** channels (`C = 0.25 bits/use`): `BSC(p = 0.21450174)` vs `BEC(e = 0.75)`.
  - Optimal sender sends $\operatorname{sign}(X)$. Optimal zero-TV generators:
    - **Policy M (Moderate, BSC-optimal)**: on received bit $\pm$, emit $\pm 0.5$ w.p. `0.75` and $\pm 1$ w.p. `0.25`; on erasure, sample $P_X$.
    - **Policy E (Extreme, BEC-optimal)**: on received bit $\pm$, emit **$\pm 1$ w.p. 100%**; on erasure, emit $\pm 0.5$ w.p. `0.5` each!
  - Claimed cross-evaluation (`J`, lower is better):
    - BSC: Policy M = **`0.035742`**, Policy E = `0.560313`, **Exact Posterior Sampling = `0.051690`** (suboptimal by +44.6%!).
    - BEC: Policy E = **`0.046875`**, Policy M = `0.056641`, **Exact Posterior Sampling = `0.056641`** (suboptimal by +20.8%!).
    - Best shared common encoder+generator across 50/50 BSC/BEC = `0.046192` vs channel-specific = **`0.041309`** (`-10.6%` relative!).
  - Removing distribution penalty ($\mathrm{TV}$ weight $\to 0$) collapses both channels to moderate outputs (`D_BSC = 0.082657`, `D_BEC = 0.132813`).
- **Verified Literature Note**: Full-text verified `2612.11440v1` (Dec 7, 2026, Chao Tian, *Nested Lattice Coding for Gaussian RDP*) uses posterior sampling + noise interpolation; check classical Wasserstein/TV RDP optimal coupling (Blau & Michaeli 2019, Theis & Wagner 2021, Yan et al. 2021, Freirich et al. 2021, Chen et al. 2022, Wagner 2022)!
- **Hostile Questions to Check**:
  1. Independently verify ALL exact numbers, randomized-policy upper bounds ($\mathbb{E}[XY]_{\rm BSC} \le \frac{5b}{16}(1+\tau)$, $\mathbb{E}[XY]_{\rm BEC} \le \frac{5}{32}$), and best shared policy (`0.046192`)!
  2. **CRITICAL NOVELTY CHECK**: In RDP theory, it is ALREADY known that for a *general* fixed encoder, optimal stochastic decoding under MSE + perfect perception is the **2-Wasserstein optimal transport coupling between the posterior mean $\hat X = \mathbb{E}[X\mid U]$ and $P_X$** (Yan et al. 2021 / Freirich et al. 2021 / Blau-Michaeli 2019), NOT posterior sampling! Does that theorem **directly predict Policy E on BEC and Policy M on BSC** (monotone quantile matching of $\hat X = \mathbb{E}[X\mid U]$ to $P_X$)?! Check that mathematically in Python right now!!
  3. Even if W2-OT quantile matching explains Policy E/M for fixed channels, is the **capacity-matched BSC-vs-BEC qualitative reversal of conditional extremeness (`25% -> 100%`)** + its consequence for diffusion/flow semantic receivers (which routinely do posterior sampling!) genuinely novel and empirically verifiable on real multi-attribute/image datasets?

---

## Candidate `Blind-4`: Counterexample Certificate Transmission Beats Every Linear, OR, Pairwise-Blind, and Reconstruction-Optimal State Code

- **Layer**: L1+L2 (Higher-order $k=3$ existential verification certificates over erasures)
- **Overturned Intuition**: Even when all single-symbol and pairwise access marginals are strictly identical, transmitting a compact existential counterexample certificate + ordinary parity achieves **100%** exact & graded verification, crushing every binary linear code, OR-pooling code, reconstruction-optimal state code, and arbitrary pairwise-blind nonlinear encoder.
- **Exact Construction & Claimed Python-Verified Result**:
  - 7 private binary tool states $X \sim \operatorname{Uniform}(\{0,1\}^7)$, 7 permitted 3-tool verification triples = **Fano plane** $\mathcal{F} = \{123, 145, 167, 246, 257, 347, 356\}$. Every 2-coloring of the Fano plane contains $\ge 1$ monochromatic triple (verified across all 128 states).
  - 4 forward bits, 1 uniformly random erasure (3 surviving bits), 0 dynamic headers.
  - Proposed: Pick a valid monochromatic triple index $j \in \{0,\dots,6\}$ (3 bits) + 1 XOR parity bit $\implies$ **`100%` exact & `100%` graded verification** ($G = \frac{1}{2}\mathbf{1}[X_i=X_j] + \frac{1}{2}\mathbf{1}[X_i=X_j=X_k]$).
  - Exhaustive baselines across all 128 states and 357,760 unordered 3-row matrices:
    - Systematic 3 state bits + 1 parity: `43.750%` exact / `62.500%` graded.
    - Best of ALL 357,760 OR-pooling matrices: `50.000%` / `75.000%`.
    - Best of ALL 357,760 binary linear matrices (even with unrestricted nonlinear decoding!): `62.500%` / `81.250%`.
    - Reconstruction-optimal direct state code ($D \le 1.5$): upper bound **`<= 41/48 = 85.417%`** / `92.708%`.
    - Arbitrary nonlinear pairwise-blind encoder across all 30 labeled Fano planes (strictly identical marginals $P(v)=3/7$, $P(u,v)=1/7$): upper bound **`<= 559/640 = 87.344%`** / `93.672%`.
- **Hostile Questions to Check**:
  1. Independently verify the Fano plane enumeration, best linear/OR bounds, the `41/48` reconstruction-optimal bound, and the `559/640` pairwise-blind bound!
  2. **CRITICAL BASELINE & REALISM CHECK**: Why is this NOT just "compute the answer at the encoder and send 3 bits + 1 parity bit (MDS) instead of sending raw data"? If the sender knows the permitted hypergraph $\mathcal{F}$ and computes the function $f(X) = \text{index of a valid triple} \in \{0,\dots,6\}$, then **source-side task execution + standard `[4,3]` MDS parity** trivially explains 100%! Compare against a **real non-trivial setting** (e.g., sender does NOT know which query/subset of constraints arrives later, OR certificate multiplicity scales with real benchmarks like SAT/Pythagorean triples/SQL joins/code testing)! Does the proposal collapse to trivial "compute-at-sender + MDS"?!

---

## Candidate `Blind-5`: Confidence Inversion Through Higher-Order Posterior Dependencies in Masked Semantic Decoding

- **Layer**: L1+L2 (MaskGIT / Discrete Diffusion parallel unmasking order under noisy channels)
- **Overturned Intuition**: Even with **exact calibrated probabilities** and **strictly identical singleton AND pairwise marginals**, increasing channel noise crosses an analytical threshold $\epsilon^* = 0.18502$ above which **anti-confidence unmasking (least confident tokens first)** strictly outperforms **confidence-first unmasking** on exact tuple accuracy, per-token Hamming, and squared count error (`-20.6%`), while confidence-first keeps better marginal Brier!
- **Exact Construction & Claimed Python-Verified Result**:
  - Two 4-binary-token joint distributions $P, Q$ over $\{0,1\}^4$ with exact identical singleton marginals $(28/41, 28/41, 25/41, 25/41)$ AND exact identical pairwise marginals.
  - 3 context bits (parity selects $P$ vs $Q$) sent through $\mathrm{BSC}(\epsilon)$ induce exact mixture posterior $P_t = (1-t)P + tQ$ with $t = (1 \pm (1-2\epsilon)^3)/2$.
  - 2-pass parallel greedy unmasking (2 tokens per pass):
    - Confidence-first commits $(A,B)$ then infers $(C,D)$; anti-confidence commits $(C,D)$ then infers $(A,B)$.
    - Exact crossover at $t = 5/8 \iff \epsilon^* = (1 - 4^{-1/3})/2 = 0.1850197$.
    - At $\epsilon = 0.20$: Anti-confidence beats Confidence-first on exact tuple error (**`82.927%`** vs `90.244%`), Hamming (`0.4451` vs `0.4634`), and count MSE (`0.6585` vs `0.8293`, `-20.6%`), while Confidence-first keeps better marginal Brier (`0.2466` vs `0.2531`).
  - Classical checks: Gaussian/MBO gives `1111` (`97.56%` error); temperature/pairwise logistic gates see identical 1st/2nd features; exact joint MAP beats both (`80.488%`) with different crossover ($t=3/8$).
- **Verified Literature Note (CRITICAL)**: Full-text verified **`2612.37904v1`** (Dec 22, 2026, Xingzi Xu & Karim Bouyarmane, *Reveal Policies in Diffusion Language Models*) and **`2612.30508v2`** (Dec 18, 2026, *Sample the Order, Not the Token*). `2612.37904v1` proves reveal policies change reachable answer laws, gives exact Bellman planning for reveal control, and proves a 2-field VoI theorem where beyond-marginal info drives nearly half the utility range of the first reveal decision!
- **Hostile Questions to Check**:
  1. Independently verify $P, Q$ marginal/pairwise equality, crossover $\epsilon^*$, and metrics!
  2. Assess overlap with `2612.37904v1` (Dec 2026) and check **what happens under stochastic ancestral sampling (standard masked diffusion) vs greedy argmax commitment**, AND whether a **real trained MaskGIT / discrete diffusion receiver** on natural data (not hand-tuned $41P, 41Q$) exhibits channel-induced confidence inversion!

---

## Candidate `Blind-6`: Relational Hallucination Window During Monotone Exact-Score Diffusion Convergence

- **Layer**: L1+L2 (Diffusion corrector dynamics & transient relational hallucination)
- **Overturned Intuition**: An exact-score diffusion corrector that **strictly monotonically reduces full latent KL divergence** to the true posterior AND keeps **every individual visible coordinate marginal exact ($\mathcal{N}(m, 1)$)** at every timestep can still pass through a predictable finite window (`steps 2..77`) of systematically WRONG modal relational predictions!
- **Exact Construction & Claimed Python-Verified Result**:
  - Target posterior for two landmarks: $U, V \stackrel{\text{ind}}{\sim} \mathcal{N}(m, 1)$, factual relation $F = \mathbf{1}[UV > 0]$ (true prob $p(m) = \Phi(m)^2 + \Phi(-m)^2 = 0.52781$ at $m=0.3$).
  - 4D latent warm-start with unit variances, opposing correlations $\operatorname{Cov}(Z_1, Z_2) = d = 0.9$, $\operatorname{Cov}(Z_3, Z_4) = -d = -0.9$, visible coordinates $U = m + (Z_1+Z_3)/\sqrt{2}$, $V = m + (Z_2+Z_4)/\sqrt{2}$ (initially cancelling: $r(0)=0$).
  - Exact preconditioned OU corrector $dZ_i = -\frac{\lambda_i}{2}Z_i dt + \sqrt{\lambda_i} dW_i$ with rates $(8, 8, 1, 1)$:
    - Latent KL decreases strictly monotonically (`1.6607 -> 0.2999 -> 0`).
    - Visible correlation becomes $r(t) = \frac{d}{2}(e^{-8t} - e^{-t})$, peaking at $t^* = \frac{\ln 8}{7} = 0.29706$ ($r(t^*) = -0.29256$).
    - For $0 < m < m_c = 0.49144$, predicted same-side probability dips below `0.5` (`0.52781 -> 0.44285 -> 0.52781`, modal error jumps `47.22% -> 52.78%`, Brier worsens `0.24923 -> 0.25644`) across $t \in (0.03564, 1.54616)$ (`steps 2..77` at $\Delta t=0.02$).
  - Equal-compute discriminating intervention: permuting rates to `(8,1,8,1)` preserves cancellation ($r(t)\equiv 0$); `(1,1,8,8)` flips to `0.61515` (`+17.23 pp` swing at identical KL!).
  - Immune to positive-kernel Gaussian smoothing ($r_{\text{smooth}} \ge 0$), MBO, logistic/temperature gating, and exact Bayes.
- **Hostile Questions to Check**:
  1. Independently verify the KL, $r(t)$, $t^*$, $m_c$, integral $q(m, r)$, and rate permutation!
  2. **CRITICAL REALISM CHECK**: Look closely at the setup: it starts from a **manually constructed warm-start with TWO exact opposing hidden correlations $+0.9$ and $-0.9$ cancelling in the visible projection**, plus an anisotropic preconditioner $(8,8,1,1)$! Why would ANY real diffusion/flow communication receiver ever sit in that exact opposing-correlation cancelling warm-start AND apply an anisotropic $(8,8,1,1)$ Langevin corrector? Also notice at $t=0$ the warm-start ALREADY gives the exact visible joint distribution $\mathcal{N}(m, 1)^{\otimes 2}$ ($r(0)=0$, optimal relation error `47.22%`), so why run a corrector at all?! Check whether any realistic learned diffusion receiver ever exhibits non-monotone relational hallucination while KL decreases!

---

## Candidate `Blind-7`: Spreading Packet Loss Cuts Pitch MSE (-53%) While Damaging Graded Audio Note Identification (+26%) Below the Universal Spread-Loss Lower Bound

- **Layer**: L1+L2 (Neural audio RVQ token grouping & bursty vs interleaved erasure paradox)
- **Overturned Intuition**: De-bursting / spreading packet losses (at identical 50% marginal erasure and 3 expected received bits) cuts Pitch MSE by **53.0%** (`36.225 -> 17.025`) while worsening graded pitch-identification loss by **+26.0%** (`0.3444 -> 0.4339`) — AND an explicit 2×3-bit bursty RVQ code strictly beats the **information-theoretic lower bound of ALL possible 6-bit spread-loss packet encoders** (`0.4089`)!
- **Exact Construction & Claimed Python-Verified Result**:
  - 32 equiprobable MIDI pitches $I = 16B + 4C + D$ ($1+2+2$ bits). Two 3-bit packets $P_1=(B,C)$, $P_2=(B,D)$ (6 bits total, MSB repeated).
  - Bursty ($r=0.4$: P(both)=0.4, P(neither)=0.4, P(one)=0.2) vs Spread ($r=0.1$: P(both)=0.1, P(neither)=0.1, P(one)=0.8). Identical 50% marginal erasure & 3 expected bits.
  - Graded target $s_i = 0.1 e_{i-1} + 0.8 e_i + 0.1 e_{i+1}$, squared error against optimal conditional expectation $R = \mathbb{E}\|s_I - \mathbb{E}[s_I\mid\text{rx}]\|^2$.
  - Bursty: MSE = `36.225`, Graded loss = **`0.344391`** (exact acc `46.25%`).
  - Spread: MSE = **`17.025`** (`-53.0%`), Graded loss = `0.433910` (`+26.0%`, exact acc `30.31%`).
  - Exact single-packet DP lower bound $R_8^* = 173/400 = 0.4325$, $R_\varnothing = 3221/5120 = 0.629102$ $\implies$ **EVERY 2×3-bit spread-loss code satisfies $R_{\text{spread}} \ge 0.1 R_\varnothing + 0.8 R_8^* = 0.408910 > 0.344391$**!
  - Survives 10% adjacent-semitone input noise (`0.383500 < 0.408910` clean lower bound!) and wider `(0.2, 0.6, 0.2)` kernel.
- **Hostile Questions to Check**:
  1. Independently verify the DP lower bound $173/400$, MSE values, graded losses, and noisy check!
  2. **CRITICAL MECHANISM & BASELINE CHECK**: Why does bursty beat spread? Simply because bursty gives 0 or 6 bits (`0.4` each) while spread gives 3 bits (`0.8` of the time), and the graded loss $R^*(b)$ is **concave** in received bits $b$ ($0.5 R^*(0) + 0.5 R^*(6) = 0.3145 < R^*(3) = 0.4325$), whereas squared-error MSE $D^*(b)$ is **convex** in $b$ ($0.5(85.25) + 0.5(0) = 42.6 > D^*(3) \approx 1.3$)! Is that pure Jensen's inequality in received bits — AND what happens as soon as you allow a **cross-note MDS block code** (coding $L$ notes together over a short latency window, e.g., $L=4$ or $L=8$ notes, where spread losses become nearly deterministic rate $R=3$ bits/note while bursty suffers outages)?! Check the exact $L$-note block-coding crossover in Python!
