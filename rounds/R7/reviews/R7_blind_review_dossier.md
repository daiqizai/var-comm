# Round 7 — Anonymized Blind Adversarial Review Dossier

You are an **independent, brutally honest hostile reviewer** evaluating **7 anonymized candidate research directions** (`Blind-1` through `Blind-7`, shuffled order, NO track labels, NO initial rankings).

## Review Mandate
For EACH of `Blind-1` through `Blind-7`, you MUST:
1. **Verify the claimed mathematics independently** (re-check equations, converses, finite-bit numbers in Python!). Flag ANY mathematical bug, edge case, or hidden assumption!
2. **Identify the simplest mundane explanation** (classical Kalman filtering, Mori-Zwanzig/AR delay embedding, standard Wyner-Ziv/dithered quantization, classical distributed RD, or trivial encoder misordering).
3. **Construct the single deadliest equal-resource baseline** (equal total bits across BOTH directions including ALL headers, equal energy, calibrated Bayesian/conditional-mean decoder, memory-matched classical filter/AR/VQ/PCA, and optimal classical allocator).
4. **Design the cheapest decisive falsification experiment** executable rapidly on our CPU / single A800 GPU with real lightweight public datasets (NO giant training runs or multi-GB downloads before verifying the phenomenon on real data!).
5. **Convert every disagreement into sharp, non-negotiable continuous-metric PASS/KILL gates** (clustered by independent statistical unit: participant / trajectory / basin / image / calendar block!).
6. **Score each candidate out of 40**:
   - Scientific Clarity & 3-Min Explainability (0–10)
   - Resistance to Equal-Resource Strong Baselines & Classical/2026 Prior Art (0–10)
   - Cheap Falsifiability & Immediate Real-Data Feasibility (0–10)
   - PhD-Level Depth & Source-AI / Channel-Adaptive Fit (0–10)
7. **Ruthless Final Selection**: **Advance at most 3** (you are explicitly encouraged to advance ONLY 1 or 2 — or 0 — if weak; NEVER pad slots!). State exact non-negotiable dev PASS/KILL gates for every advanced candidate.

---

## `Blind-1`: The Conditional Value of Age (Receiver Side Information Reverses Freshness Priority)
- **Question**: Can improving the timeliness probability $p$ of a receiver's local sensor force a remote AI encoder (32 bits across 32 modes, 1 bit/mode) to prioritize a **5-step-old** observation $O = e_1^\top Z_{t-5}$ over a **1-step-old** observation $F = e_1^\top Z_{t-1}$ that is `7.72×` more predictive in isolation — even across **arbitrary joint nonlinear remote encoders** $M(F^{32}, O^{32})$?
- **Exact Math Claimed**: Rotating 2D modes $Z_t = \sqrt{0.6} R_{\pi/8} Z_{t-1} + \sqrt{0.4}\epsilon_t$ ($\operatorname{Cov}(F,O)=0$, $a=0.6$, $b=0.6^5=0.07776$). Local sensor sends 6-bit first coordinate ($\epsilon < 0.0041$, 192 bits) arriving on-time w.p. $p$. Gaussian RD converse claims ANY joint encoder must cross $r^*(0.01) < 0.5$ (fresh) to $r^*(0.995) > 0.5$ (old; old-only 1-bit gain `0.04950` beats even uncompressed fresh `<= 0.00708` at $p=0.995$!).
- **Intervention**: Rotate local sensor orientation $A_0 = v_F^\top Z_t \to A_{\pi/2} = v_O^\top Z_t$ holding all bits, trajectories, and deadlines fixed!
- **Closest 2026 Literature**: `2612.18345v1` (Dec 2026, *Constrained Online Feature Refreshing for Distributed Inference with Stale Inputs* — full-text verified) and `2612.13438v2` (`LeapBot-CE`, Dec 2026). Neither proves an *older* observation of the *same* signal beats an uncompressed *fresher* observation.
- **Proposed Real Data**: Real voiced speech (`LibriSpeech` / `FSDD` / `Common Voice`) or periodic sensor signals with speaker-disjoint splits, causal filterbanks/encoders, vs Kalman smoother & optimal remote RD.

---

## `Blind-2`: Intermediate-Rate Dynamical Collapse (Loss of Dynamical Closure in Latent Rollout)
- **Question**: Can transmitting **more** true latent coordinates (32 -> 64 -> 96 bits) make an otherwise population-optimal 1-step autoregressive decoder predict the future **catastrophically worse** at intermediate rates (non-monotone rate–horizon surface: $\partial D_1/\partial R < 0$ while $\partial D_H/\partial R > 0$)?
- **Exact Math Claimed**: Stationary 3D energy-conserving rotation $X_{t+1} = U X_t$ around $n=(\sqrt{3}/2, 0, 1/2)$ with $\omega = 2\pi/H$ ($U^H=I$). Nested quantized representations $Z_1=(x)$, $Z_2=(x,y)$, $Z_3=(x,y,z)$ with exact population-optimal 1-step conditional predictors ($a = 3/4 + \frac{1}{4}\cos\omega$, $B = [[a, -s/2],[s/2, c]]$). As $H \to \infty$, $B^H \to -I$ (half-frequency drift!): $D_H^{(1)} \to 0$, $D_H^{(2)} \to 4$, $D_H^{(3)} = 0$! With finite 8-bit Gaussian quantizers (`32 / 64 / 96` bits, $H=16$): going 32 -> 64 bits cuts **1-step MSE 32.2×** (`0.03778 -> 0.00117`) yet **INCREASES full-cycle MSE 37.6×** (`0.07012 -> 2.63869`) because $P U^H P^\top \neq (P U P^\top)^H$!
- **Intervention**: At 64 bits, change ONLY whether the unresolved coordinate initialized at its conditional mean is retained internally during rollout (`P^T P U x` vs `U x`) — zero extra bits!
- **Closest 2026 Literature**: `2610.21370v2` (Oct 2026, *Aligning Latent Rollout for Consistent PDE Emulation* — full-text verified) & `2606.14918v1` (Jun 2026, *Mori-Zwanzig GNNs* — full-text verified). Neither studies intermediate-rate non-monotone collapse in progressive latent compression.
- **Proposed Real Data**: Real periodic human kinematics (`UCI HAR` smartphone 50 Hz inertial walking/stair trajectories, 30 participants, participant-clustered splits, CC-BY-4.0) vs memory-matched AR($p$), delay embedding, Kalman predictor, direct multi-horizon regression, and PCA+PVQ.

---

## `Blind-3`: The Value of a Question (Interactive Query-First vs Evidence-First Deadline Reversal)
- **Question**: When a remote retrieval agent holds 8 independent 7-dim continuous evidence blocks ($X_1,\dots,X_8 \sim \mathcal{N}(0, I_7)$) and only the decision agent knows which block $J \in \{1..8\}$ matters before a 100 ms deadline, can a **3-bit query** beat **EVERY possible one-way evidence encoder** at identical 72-bit total cost (explicitly charging 16-bit packet headers on BOTH packets: `evidence-first = 16+56 = 72b`, `query-first = (16+3)+(16+37) = 72b`) even with **15% complete deadline failures**?
- **Exact Math Claimed**: Gaussian RD converse forces ANY 56-bit one-way encoder to satisfy $D_E \ge 2^{-2} = 0.25$ (even header-free 72-bit one-way satisfies $D_E \ge 0.16824$). Query-first with elementary 5-bit uniform scalar quantization achieves $D_Q \le 1 - q + 0.016763 q \le 0.16425$ at $q = 0.85$ (`-34.3%` guaranteed MSE reduction!), while reversing strictly below $q < 2/\pi = 0.63662$ (where 1-bit sign coding gives `0.36338 < 1-q`).
- **Intervention**: Sweep ONLY reverse-path delay probability $1-q$ (holding evidence, budgets, headers, and forward delivery identical) + permuted-query control!
- **Closest 2026 Literature**: `2612.05427v2` (Dec 2026) & classical interactive RD; challenges universal forward-context encoding under realistic deadline + packet-header accounting.
- **Proposed Real Data**: Real multi-region hourly demand/forecast error or continuous multi-entity financial/weather/grid telemetry (`EIA-930` / public multivariate time series, non-overlapping weekly blocks) vs covariance-aware joint PCA-VQ across all blocks & partial-query hybrids.

---

## `Blind-4`: The Posterior Refinement Paradox (Non-CND Structural Distortion Under Exact Posterior Sampling)
- **Question**: Can a **perfectly calibrated exact conditional posterior sampler** become **strictly less structurally accurate** as it receives nested refinement bits — even while reconstruction MSE strictly drops (`-67%`) and realism stays exact?
- **Exact Math Claimed**: Unoriented texture axis $\theta \sim \mathrm{Unif}[0, \pi)$ represented by $X(\theta) = (\cos 2\theta, \sin 2\theta, \sqrt{2}\cos 4\theta, \sqrt{2}\sin 4\theta)$ ($\|X\|^2=3$) under continuous antipodal Wasserstein axis distance $D_{\text{axis}}(\theta, \hat\theta) = 2 - 2|\cos(\theta-\hat\theta)|$. Progressively quantizing $\phi = \theta \bmod (\pi/2)$ into $m=1..64$ bins (`32..128` bits across 16 patches) drops MSE `6.000 -> 2.003` (`-67%`) while INCREASING exact posterior-sampling $D_{\text{axis}}$ `0.727 -> 0.992` (`+37%`)! At equal 64 bits, equal MSE (`2.758`), equal energy, and equal MI (`2` bits/patch), direct angle vs folded angle separates $D_{\text{axis}}$ by **8.8×** (`0.101` vs `0.883`)! General kernel criterion: $\mathbb{E}[F(P_{\text{ref}})] - F(P) = p(1-p)\iint d(x,y)\,d(P_1-P_2)(x)d(P_1-P_2)(y) > 0$ iff $d$ fails to be conditionally negative-definite (CND)!
- **Intervention**: Toggle ONLY whether the 2-bit refinement targets $2\theta$ vs $4\theta$ (identical MSE!), and sweep metric interpolation $D_\alpha = (1-\alpha)[1-\cos 2(\theta-\hat\theta)] + \alpha D_{\text{axis}}$ without changing the codec!
- **Closest 2026 Literature**: `2605.09921v2` (May 2026, RDP under indirect observation) & Yan et al. (ICML 2022). Neither derives the Schoenberg CND characterization of posterior-sampling refinement reversals.
- **Proposed Real Data**: Directional natural texture patches (`DIV2K` / clean unexposed natural images, image-clustered splits) with frozen features / ordinary progressive PCA ordering vs posterior mean & direct Bayes axis estimation.

---

## `Blind-5`: Communicating Nonlinear Energy Transfer (Zero Instantaneous MSE -> Globally Optimal Future Forecasting)
- **Question**: In conservative nonlinear mode-coupled dynamics ($\dot x = -yz, \dot y = -xz, \dot z = 2xy$), can a telemetry bit that gives **ZERO current-state MSE improvement** ($D(0)=1.0$ vs $0.5$) become **globally optimal** across all binary partitions for forecasting future trajectories — AND flip globally optimal purely when **update gap burstiness changes at identical mean interval $\mathbb{E}[L]=1$**?
- **Exact Math Claimed**: Exact solution $x(t)=\frac{a}{\sqrt 2}\operatorname{sech}(t)$, $y(t)=\frac{b}{\sqrt 2}\operatorname{sech}(t)$, $z(t)=ab\tanh(t)$ ($a,b\in\{\pm 1\}$). Interaction bit $M=ab$ gives $D_{\text{inter}}(0)=1.0$ (useless at $t=0$), beats coordinate bits $a$ or $b$ for all $t > 0.65848$, and integrates to $J_{\text{coord}} = 1 - A/2$, $J_{\text{inter}} = A$ where $A = \mathbb{E}[\tanh L]/\mathbb{E}[L]$. At identical $\mathbb{E}[L]=1$: regular $L=1$ favors coordinate (`0.619` vs `0.762`), whereas bursty $L \in \{0.2\,(0.75), 3.4\,(0.25)\}$ flips to interaction (`0.398` vs `0.801`, **`-50.4%` continuous trajectory MSE!**), surviving RK4 initial-state perturbations!
- **Intervention**: (1) Replace nonlinear dynamics with linear system matching short-term covariance; (2) vary gap dispersion at fixed mean throughput; (3) shuffle one coordinate sign across initial conditions.
- **Closest 2026 Literature**: `2612.26515v1` (Dec 2026, *Finite-Alphabet Action-Risk Design under Packet Erasures* — full-text verified). Does not show zero-instantaneous-MSE interaction coding or equal-mean burstiness inversion.
- **Proposed Real Data**: Real reduced-order nonlinear fluid/oscillator POD modes (e.g., oscillating cylinder / real coupled dynamical benchmarks) vs trajectory-domain Lloyd VQ, Kalman/DPCM, and quadratic-feature predictive coding.

---

## `Blind-6`: Failure Correlation Reverses Optimal Factorization of Distributed Neural Representations
- **Question**: When two distributed encoders without inter-encoder communication each send 96 bits over erasures with **identical marginal reliability `0.5`**, can making packet failures **positively correlated** ($q = P(S_1=S_2=1) \in \{0.001, 0.480\}$) force ANY optimal nonlinear distributed encoder to shift over half its information budget from independently useful unary features $U_i$ to individually useless multiplicative interaction features $X_i$ (targeting $X_1 X_2$)?
- **Exact Math Claimed**: 32 pairs $(U_{ij}, X_{ij}) \sim \mathcal{N}(0,1)$, $D = \mathbb{E}[w(U_1-\hat U_1)^2 + w(U_2-\hat U_2)^2 + (X_1 X_2 - \widehat{X_1 X_2})^2]$ ($w=0.02$). 3-bit Gaussian quantizer ($g=0.962239$) gives $D_U = 1.02076$ vs $D_X(q) = 1.04 - q g^2$ (crossing at $q^* = 0.02079$; at $q=0.48$, $D_X = 0.59557$!). Gaussian RD converse proves EVERY distributed nonlinear encoder crosses $r_X^*(0.001) < 1.5$ to $r_X^*(0.48) > 1.5$.
- **Intervention**: Flip ONLY multiplicative target $X_1 X_2$ to additive target $X_1 + X_2$ (interaction reversal must vanish!) + branch-gate difference-in-differences $\mathcal{I} = -0.4435$.
- **Closest 2026 Literature**: Classical distributed RD & `2611.00648v1` (SC-DJSCC). Separate from single-sender MDS because two distributed cameras cannot coordinate joint parity!
- **Proposed Real Data**: Real stereo correlation volumes (`Middlebury` / `KITTI`) with frozen feature extractors & lightweight distributed bottlenecks vs optimal classical distributed VQ / interaction-aware allocation.

---

## `Blind-7`: The Half-Cell Paradox (Deliberately Staggered Quantization Grids Cut Fused Bayes MSE by 72%)
- **Question**: When two distributed agents independently measure adjacent values of a slowly varying continuous quantity ($W \sim \mathrm{Unif}[0,64)$, $X = W + D$, $D \sim \mathrm{Unif}[-1, 1]$) using identical 3-bit modulo residue encoders with **ZERO individual mutual information** ($I(D;M_A) = I(D;M_B) = 0$), can **deliberately misaligning Agent B's grid by half a quantization cell ($\alpha = 1/2$)** slash exact Bayesian fused difference MSE by **72%** (`0.04452 -> ~0.0124`) at identical rate, step size, and headers?
- **Exact Math Claimed**: Step $\Delta = 2/7$, $M_A = \lfloor W/\Delta \rfloor \bmod 8$, $M_B = \lfloor X/\Delta + \alpha \rfloor \bmod 8$. Aligned ($\alpha=0$) aliases extreme tails to the same residue ($D_0 = 962/21609 = 0.04452$); staggered ($\alpha=1/2$) eliminates extreme sign ambiguity!
- **Intervention**: Sweep ONLY relative grid phase $\alpha \in [0, 1)$ holding step size $\Delta$, bitrates, headers, and Bayesian fusion decoder fixed — plus benchmark against **retuned step-width aligned encoders** ($\Delta_{\text{opt}}$ at $\alpha=0$)!
- **Closest Literature**: Classical distributed functional compression (`1011.5496v2`, `2009.12879v2` Hyper Binning) and subtractive/non-subtractive dithering.
- **Proposed Real Data**: Adjacent monthly CPI-U log-changes (`BLS CPI-U`, public domain, calendar-year block bootstrap) or real continuous sensor differences vs width-optimized aligned encoders and jointly optimized distributed scalar quantizers!
