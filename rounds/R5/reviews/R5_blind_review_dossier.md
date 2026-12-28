# Round 5 — Anonymized Blind Adversarial Review Dossier

You are an **independent, brutally honest hostile reviewer** evaluating **7 anonymized candidate research directions** (`Blind-1` through `Blind-7`, presented in shuffled order with NO track labels, NO proposer names, and NO initial rankings).

## Review Mandate
For EACH of `Blind-1` through `Blind-7`, you MUST:
1. Find a **simpler mundane explanation** (what ordinary compression, coding, calibration, or systems trick explains the claimed effect away?).
2. Construct the **single deadliest equal-resource baseline** (equal total bits in BOTH directions, equal energy, calibrated continuous confidence, zero-pilot causal channel inference or oracle channel law, parallel batching where relevant).
3. Design the **cheapest decisive falsification experiment** that can kill it quickly (prioritizing CPU / exact math / frozen models / real public annotations — NO expensive training until the phenomenon is verified!).
4. Convert disagreements into **sharp, quantitative pass/fail predictions** (mechanisms that are informative whether positive or negative AND genuinely 3-minute-explainable!).
5. Score each candidate out of 40 across:
   - Scientific Clarity & 3-Min Explainability (0–10)
   - Resistance to Equal-Resource Strong Baselines (0–10)
   - Cheap Falsifiability & Real Public Data Availability (0–10)
   - PhD-Level Depth & Source-AI / Channel-Adaptive Fit (0–10)
6. Deliver a ruthless final selection: **advance at most 4** (and you are explicitly allowed to advance 2, 3, or even 0 if candidates are flawed — NEVER pad slots!). State explicitly which candidates to **ADVANCE**, **DEFER**, or **KILL**, and specify exact non-negotiable dev pass/kill gates for every advanced candidate!

*(Note on environment constraints: we have fast CPUs, A800 GPUs with `sd15_fp16`, `dinov2_wreg_base`, and local `VAR` source assets; we can acquire lightweight public datasets via GitHub/HuggingFace/PhysioNet such as `MIT-BIH`, `ChartQA`, `Moving AI MAPF`, `CORD-v2`, `FUNSD`, `CLINC150`, `FSDD`, `BBH`; large gated/multi-GB downloads like `nuScenes` or `MVTec LOCO AD` may require verifying public accessibility or clean public anomaly/fact proxies.)*

---

## `Blind-1`: Channel-Conditioned Context Retrieval (Erasure Geometry × Source Change Entropy)
- **Question**: When 4 distributed cameras observe a changing 2×2 scene and burst losses erase 2 cameras (50% marginal delivery per camera), how does spatial erasure geometry ($r = P(\text{row pair survives})$ vs $1-r = P(\text{column pair survives})$) × source change entropy $h = H_2(p)$ determine whether 1 charged feedback bit to a remote historical archive beats ANY universal distributed archive code?
- **Exact Analytical Separation Claimed**: With $X_i \sim U(\{0,1\}^n)$, $Y_i = X_i \oplus D_i$, $D_{ij} \sim \text{Bern}(0.3)$, $n=64$, $r=0.9$, 1 noisy feedback bit (3% flip) gives exact change recovery $\ge 87.30\%$ while ANY arbitrary blind archive code granted $+1$ reliable forward bit AND genie knowledge of all 4 current camera views achieves $\le 45.11\%$. Predicts 3 distributed-source-coding regimes: $h<1/2$ (universal wins), $1/2<h<2/3$ (1 bit picks 3-region overlap), $h>2/3$ (must specialize), plus orientation reversal ($r=0.9$ row vs $r=0.1$ column at identical 50% per-camera reliability).
- **Closest Literature**: `CST` (`arXiv:2608.22115`, Aug 2026 full-text verified — PID query-response for fixed sensors, no erasure-geometry reversal or $h$-phase boundary) + classical Slepian-Wolf distributed source coding.
- **Proposed Cheapest Test**: Verify finite-block counting bounds + extract real change masks from public aerial/document/scene change pairs (e.g., `LEVIR-CD` or real multi-region change benchmarks), comparing 1-bit mask-selective archive retrieval vs universal Slepian-Wolf syndrome coding at equal total bits.

---

## `Blind-2`: The Price of One Plausible World (Cyclic Posterior Inconsistency under Source Quantization)
- **Question**: How much factual accuracy must a generative receiver sacrifice when required to emit ONE globally consistent reconstruction from an uncertain posterior whose individually most probable facts contradict one another?
- **Exact Analytical Separation Claimed**: Define consistency cost $G(Y) = R_{\text{scene}}(Y) - R_{\text{ind}}(Y) \ge 0$. For uniform 3-bar rankings (6 states) compressed to 1 noiseless bit: Cyclic partition `{ABC,BCA,CAB}` vs Consistent partition `{ABC,ACB,BCA}` have IDENTICAL rate (1 bit), IDENTICAL conditional entropy ($\log_2 3$), and IDENTICAL 2/3 marginal confidence on every pairwise comparison, YET best single valid chart accuracy is **55.56% vs 66.67%** ($G = 11.11$ pp vs $0$ pp)! (Also notes a better direct 1-bit ranking code achieves 77.78%!)
- **Closest Literature**: Jiang et al. 2010 (*Combinatorial Hodge theory & Kemeny ranking*); Uncertainty-Perception tradeoff (NeurIPS 2024). Neither links source quantization partitions to cyclic posterior inconsistency $G(Y)$.
- **Proposed Cheapest Test**: Use public real bar-chart numerical tables (`ChartQA` / `DVQA`, reachable via HuggingFace!) with 3–6 bars; build low-rate scalar/PCA-VQ/structured VQ codebooks over real tables, enumerate exact $R_{\text{ind}}$, $R_{\text{scene}}$ (Kemeny optimal valid chart), posterior-sampled chart error, and $G(Y)$ on held-out charts vs direct ranking compression.

---

## `Blind-3`: The Meaning of Silence (Dispersed vs Burst Erasures Flipping Nonlinear Event-History Summaries)
- **Question**: When an event-triggered sensor transmits only upon events (no feedback) plus a periodic small summary bit, how does **same-mean temporal erasure correlation** (dispersed vs burst loss at identical 20% loss) flip the optimal finite-rate summary partition distinguishing genuine silence from erased events?
- **Exact Analytical Separation Claimed**: For a 4-slot renewal event process ($P(1|0)=0.9, P(1|1)=0$) + 1-bit summary over 20-slot dispersed vs 4-slot burst loss (both exactly 20% erasure), exhaustive enumeration of all 128 1-bit partitions under exact Bayes decoding (with true channel law!) gives: best linear parity `0.1689 / 0.1841` bits; dispersed-optimal summary `0.1500` (dispersed) vs `0.1968` (burst, `+12.4%` worse); burst-optimal summary `0.2566` (dispersed, `+71.1%` worse) vs `0.1751` (burst).
- **Closest Literature**: Classical event-based estimation under packet drops (IFAC 2017); no 2025–2026 arXiv paper studies equal-loss dispersed vs burst crossover of optimal finite-rate summary partitions.
- **Proposed Cheapest Test**: Real public human ECG heartbeat event timestamps from **`MIT-BIH Arrhythmia Database v1.0.0`** (PhysioNet, ODC-By-1.0, 47 independent participants, 110,000 expert beat annotations — confirmed reachable!), quantizing inter-beat events into slots, comparing learned/enumerated nonlinear summaries vs modulo counters, linear parity/interleaved FEC, delta timestamps, and periodic non-event-triggered coding under exact HMM/renewal Bayes inference at equal total bits and latency!

---

## `Blind-4`: Noise or Novelty? Pre-Quantization Complementary Evidence vs Post-Quantization FEC
- **Question**: When a generative receiver observes a low-likelihood representation that could be EITHER channel corruption (should trust prior) OR a genuine rare anomaly/fact (prior would erase the defect), when is allocating bits to **pre-quantization complementary source evidence** $W$ ($I(F;W\mid Z)>0$) strictly better than spending those bits on **post-quantization parity/FEC** $P$ ($I(F;P\mid Z)=0$)?
- **Exact Analytical Separation Claimed**: Rare fact $P(F=1)=0.05$, primary observation $Z$ (4% error), weaker conditionally independent secondary evidence $W$ (8% error), 2 BSC uses. Exact enumeration of all 256 deterministic encoders with exact Bayes decoder: at $p=0.05$, conditional confirmation `(Z, Z & W)` gives factual log-loss `0.09108` bits vs repetition `(Z, Z)` `0.12630` (**28% reduction**), while repetition wins at high noise ($p=0.30$: `0.24934`) and independent `(Z, W)` wins at low noise ($p=0.01$: `0.05838`).
- **Closest Literature**: `SAVAR` (`arXiv:2611.11200v1`, Nov 2026 full-text verified — early VAR tokens + caption for extreme noiseless compression) + `MOSAIC` (`arXiv:2612.12532v1`). Neither isolates $I(F;W\mid Z)>0$ vs $I(F;P\mid Z)=0$ under joint source novelty & channel corruption.
- **Proposed Cheapest Test**: Clean-channel first! Freeze a visual tokenizer / autoencoder (e.g., `SD1.5` VAE / VQGAN / DINOv2 bottleneck) on real normal-vs-anomalous or rare-fact images/documents; measure whether true anomalies/rare facts are erased in $Z=Q(X)$ (`H(F|Z)`) and whether quantized pre-quantization residual evidence $W(R)$ beats BOTH equal-bit FEC on $Z$, conditional resampling control $P(W\mid Z)$, direct PCA-VQ of residuals, and a calibrated 1-byte anomaly score!

---

## `Blind-5`: Abandoning Successive Refinement (1-Bit Horizon Predictability Reversing Incompatible Semantic Commitments)
- **Question**: Even against an arbitrarily powerful progressive/nested (Matryoshka) semantic encoder granted +1 reliable forward bit and oracle receiver CSI, when does a **1-bit delayed prediction of channel horizon persistence** ($\rho$ vs $1-\rho$ at identical 50% mean delivery) justify switching the sender to fundamentally incompatible semantic representations?
- **Exact Analytical Separation Claimed**: Independent compact task $A \in \{0,1\}^n$ and detailed task $B \in \{0,1\}^{2n}$, utility $\mathbf{1}[\hat A=A] + 1.5\mathbf{1}[\hat B=B]$, channel delivers $n$ or $2n$ bits (50/50 symmetric Markov persistence $\rho$). At $n=12, \rho=0.95$, ANY blind progressive encoder (even +1 guaranteed reliable forward bit + oracle receiver CSI) satisfies $U_{\text{blind}} \le 1.00073$, whereas 1-bit delayed feedback achieves $U_{\text{adaptive}} \ge 1.21250$; and $\rho=0.95$ vs $\rho=0.05$ reverses optimal sender representation at identical 50% mean delivery!
- **Closest Literature**: **`Matryoshka Semantic Learning`** (`arXiv:2612.29112v1`, Dec 17 2026, full-text verified — explicitly builds one nested successively refinable semantic embedding for wireless block fading/erasures) + Equitz & Cover (1991) *Successive Refinement*. Directly tests when Matryoshka/progressive semantic learning fails!
- **Proposed Cheapest Test**: Before training any neural codec, measure empirical refinement gap $G_{\text{refine}} = \frac{U^*_{\text{short}}+U^*_{\text{long}}}{2} - U^*_{\text{progressive}}$ on real multi-attribute/multi-task structured datasets (e.g., real multi-label image/document/intent/chart tasks where compact vs detailed semantic targets have measurable mutual information $I(A;B)$ — sweeping from nested $I(A;B)=H(A)$ to incompatible $I(A;B)\approx 0$ — and directly testing a frozen-backbone Matryoshka-trained neural encoder vs horizon-switched specialized encoders at equal total bits including the charged feedback bit!).

---

## `Blind-6`: Cross-Scale Semantic Avalanches in Visual Autoregressive Generation ($J_{ab}$ & Clean-Continuation Replay $J_{\text{prop}}$)
- **Question**: Do multi-scale visual autoregressive models exhibit **superadditive factual failures** where two individually tolerable token errors (coarse $a$ + middle $b$) jointly trigger a wrong semantic interpretation ($J_{ab}=L_{11}-L_{10}-L_{01}+L_{00} > 0$), and is that interaction specifically caused by autoregressive cross-scale conditioning ($J_{\text{prop}} = J_{\text{live}} - J_{\text{replay}}$) rather than nonlinear VQ decoding?
- **Closest Literature**: `AID-VAR` (`arXiv:2605.24843`, May 2026 full-text verified — single-scale noise patch Lipschitz amplification in VAR) + `EAAR` (`arXiv:2612.09566v1`, Dec 2026 full-text verified — VAR speculative verification) + `SAVAR` (`arXiv:2611.11200v1`). None isolates second-order cross-scale pair interaction $J_{ab}$ or separates autoregressive propagation via clean-continuation replay.
- **Proposed Cheapest Test**: Use pretrained frozen `VAR` (note: local VAR model assets exist on disk; need to verify pretrained clean reconstruction quality on structured scenes with verifiable object count/attributes like CLEVR or ImageNet/real scenes before claiming count/attribute avalanches!), perturb coarse $a$ and middle $b$ tokens in a $2\times 2$ factorial design, compare live autoregressive continuation vs saved clean-continuation replay (`J_prop`), and check probability-weighted operational impact under equal-bit UEP/MDS!

---

## `Blind-7`: Communicating Freedom to Act (Option-Preserving Commitments under Late Goal Revelation)
- **Question**: When decentralized agents receive private goal updates *after* communicating over an erasure link, can transmitting a compact **mutually compatible trajectory subset** $(A', B')$ outperform compressed trajectory intentions AND equally replanning spatial corridor reservations?
- **Exact Analytical Separation Claimed**: Toy 2-mode, 2-route late-goal model with 25% erasure shows single-route commitment drops from `75%` (early goal) to `37.5%` (late goal), while 2-route compatibility commitment stays `75%` (difference-in-differences $+37.5$ pp), though concedes a conventional reservation preserving both routes matches it.
- **Closest Literature**: Distributed leases (Gray & Cheriton 1989), PIBT (IJCAI 2019), planning under communication loss (`2201.06619`).
- **Proposed Cheapest Test**: CPU grid simulation on public `Moving AI MAPF` benchmark maps (reachable!), enumerating $8\times 8$ candidate trajectory compatibility matrices under early vs late goal revelation with equal local replanning and zero-collision guarantee on erased messages.
