# Round 25 — Anonymized Double-Blind Review Dossier (`Blind-1` through `Blind-7`)

> All proposer identities, internal names, and initial rankings have been stripped. Each candidate must be judged ruthlessly on: (a) simpler alternative explanations, (b) the single most lethal classic/AI baseline, (c) whether a cheap falsifiable pilot (`<= 15` A800 GPU-min or `<= 15` single-thread CPU-min) cleanly distinguishes `H1` vs `H2` regardless of positive/negative sign, (d) alignment with our 24 established historical laws (`Laws 1–24B`), and (e) clean data independence (`0/18` locked confirmation holdouts MUST remain strictly untouched!). You are explicitly authorized to **KILL ALL 7** if none clears a rigorous PhD scientific bar.

---

## `Blind-1` — Causal Autoregressive Error Propagation vs Coarse-Token Spatial Entanglement Under Substitution vs Erasure (Layer 1 · Visual Autoregressive Receiver)
- **Phenomenon / Prediction**: In a coarse-to-fine multi-scale visual autoregressive receiver (e.g., frozen `VAR-d16 + VQ-VAE` transmitting coarse scales `s <= k` and autoregressively generating finer scales `s > k`), a plausible wrong coarse-token substitution (e.g., nearest codebook neighbor / high-cosine confusion) is predicted to cause **worse downstream semantic/factual damage** — including spreading errors to spatially untouched regions whose own transmissions are intact — than an explicit erasure/masked token, because finer scales treat the erroneous coarse token as self-fulfilling conditioning evidence.
- **Competing Explanations**:
  - `H1 (Autoregressive Self-Fulfilling Amplification)`: Downstream Transformer scales amplify the coarse error by hallucinating coherent fine-scale details consistent with the wrong coarse token.
  - `H2 (VQ-VAE Residual-Accumulator Spatial Entanglement)`: Coarse tokens directly overlap wide spatial receptive fields inside the VQ-VAE decoder `f_hat`; apparent propagation comes from rendering entanglement rather than autoregressive conditioning.
- **Decisive 2×2 Causal Intervention**: Hold the clean image and sampling noise fixed; inject a single controlled coarse-token substitution (or explicit erasure) at scale `k` and compare:
  1. `Free AR`: Corrupted coarse token enters BOTH `f_hat` renderer AND autoregressive conditioning for finer scales.
  2. `History-Only Corrected / Clamped Fine`: Corrupted coarse token stays in `f_hat`, while clean coarse conditioning (or cached clean fine-scale tokens) drives finer scales -> isolates pure `H2`.
  3. `Renderer-Clean, History-Corrupted`: Clean coarse token in `f_hat`, corrupted coarse token ONLY in AR conditioning -> isolates pure `H1`.
  4. `Plausible Substitution vs Explicit Erasure` (same coarse scale & bit cost, plus checksum-protected selective omission vs uniform CRC).
- **Lethal Baselines**: Pure hierarchical VQ decoder without AR feedback (`Clamped Fine`); uniform block-level CRC + erasure decoding at equal total bits (charging all 6-bit addresses + checksum bits); simple token-energy / codebook-distance sensitivity ranking.
- **Closest Literature**: `arXiv:2605.24843v1` (`AID-VAR`, May 2026, full text verified) studies unconditional ImageNet FID drift + GAN-guided correction, NOT communication-injected substitution-vs-erasure or the causal 2×2 `f_hat`-vs-AR-history separation on grounded semantic/object/digit tasks.
- **Ideal Data & Metrics**: Multi-digit / multi-object grounded datasets (`SVHN` full numbers / `CLEVR` / `COCO` with non-overlapping object bounding boxes or attribute/OCR ground truth), measuring excess semantic/factual error on initially unaffected regions, substitution-minus-erasure gap, and causal fraction eliminated by history-only clamping.

---

## `Blind-2` — Informative Omission via Shared Randomized Selection Thresholds (Layer 1 · Sender Semantic Coding)
- **Phenomenon / Prediction**: When transmitting only `K` out of `N` spatial cells (e.g., `K=8` of `N=64` cells of a spatial count/density map, paying explicit 6-bit address + 6-bit quantized value = `96` bits/image), adding a **source-independent shared random offset schedule** $r_i$ before Top-K selection allows the receiver to exploit exact omitted-cell inequality constraints ($x_j + r_j \le \tau$), allegedly outperforming deterministic Top-K transmission even though randomized selection occasionally drops larger individual cells.
- **Competing Explanations**:
  - `H1 (Informative Omission)`: Realized shared offsets encode tight, source-dependent upper-bound information about every omitted cell.
  - `H2 (Spatial Coverage / Sampling Variance)`: Any gain comes purely from broader spatial sampling coverage; knowing the realized offsets adds negligible value over marginalizing them out.
- **Decisive Intervention**: Transmit the EXACT SAME `96`-bit packets generated with shared offsets $r_i$; decode with matched Bayesian/neural decoders given (a) exact realized $r_i$ vs (b) only the distribution of $r_i$ (marginalized out).
- **Lethal Baselines**: Deterministic Top-K with exact selection-aware Bayesian decoder (which ALREADY knows $x_j \le x_{(K)}$ for all omitted cells without adding noise $r_i$!!); uniform coarse quantization (`1.5 bits/cell` across all 64 cells = `96` bits with ZERO address overhead!); classical 2D-DCT/wavelet transform coding with explicitly charged addresses.
- **Ideal Data & Metrics**: Real spatial count/density grids (e.g. `UCF-QNRF` crowd count grids or real spatial imagery grids), evaluating omitted-cell MAE and total-map MAE at strictly equal `96` serialized bits.

---

## `Blind-3` — Hard-Decision vs Exact Channel-Hypothesis Marginalization in Generative Receiver Uncertainty Calibration (Layer 1+2 · Trustworthy Channel-Ambiguous Reception)
- **Phenomenon / Prediction**: When a discrete generative receiver (e.g., neural speech codec + ASR/generative decoder) decodes over a noisy/ambiguous discrete channel, repeated stochastic sampling from a hard-decoded code sequence yields near-unanimous answers even when wrong — creating high-confidence semantic errors precisely when transmission ambiguity demands caution.
- **Competing Explanations**:
  - `H1 (Missing Observation Uncertainty)`: Hard token decisions erase competing channel hypotheses; exact marginalization over soft channel candidates $(c_1, c_2)$ with posterior weights $(p, 1-p)$ restores semantic calibration.
  - `H2 (Intrinsic Generative Overconfidence)`: Even under exact candidate marginalization (and even when conditioned on the true clean packet), the generative model assigns overconfident probabilities to familiar semantic words.
- **Decisive Intervention**: Construct a controlled 2-candidate ambiguous packet channel with exact known posterior weights $(p, 1-p)$ (independently paired packets + noisy channel indicator); compare hard-decision repeated sampling vs exact 2-hypothesis marginalization on the exact same frozen generative receiver, stratified by candidate-agreement vs candidate-disagreement cases.
- **Lethal Baselines**: Single-pass discriminative semantic classifier with temperature scaling given packet reliability $p$ and candidate disagreement; simple abstention threshold on channel posterior $p$ alone (`abstain if max(p, 1-p) < τ`, ZERO generative sampling!).
- **Ideal Data & Metrics**: `Google Speech Commands v2` or `LibriSpeech` (speaker-disjoint units), evaluating word-level Brier score, NLL, selective risk–coverage AURC, and error rate among predictions `> 95%` nominal confidence.

---

## `Blind-4` — Exact LP Observation–Output Coupling: Is Factual Hallucination Fundamentally Required for Perceptual Realism? (Layer 1 · Foundational RDP–Factuality Theory)
- **Phenomenon / Prediction**: Two generative receivers can achieve the EXACT SAME output distribution $P(\hat X) = P(X)$ (zero perceptual divergence) and identical expected distortion $\mathbb E[d(X,\hat X)] \le D$, yet exhibit sharply different factual/class error — implying much empirical generative hallucination comes from suboptimal observation-to-output coupling rather than fundamental RDP impossibility.
- **Competing Explanations**:
  - `H1 (Fundamental Incompatibility)`: Maintaining $P(\hat X)=P(X)$ and distortion $\le D$ under limited rate inevitably forces near-maximal factual error.
  - `H2 (Suboptimal Observation–Output Coupling)`: Standard posterior-sampling or conditional generators couple realistic outputs to wrong observations; optimal LP reassignment slashes factual error at zero perceptual or distortion cost.
- **Decisive Intervention**: On a finite-source benchmark with an exact enumerable posterior $P(X \mid Y)$, hold $P(\hat X)=P(X)$ and $\mathbb E[d(X,\hat X)] \le D$ fixed and solve the exact linear program over couplings $Q(\hat x \mid y)$ minimizing expected factual error $\mathbb P(c(\hat X) \ne c(X))$.
- **Lethal Baselines**: Posterior class-MAP decoding followed by class-conditional representative/marginal sampling (does simple class-MAP + class-conditional matching already hit the LP optimum?); direct theoretical overlap with Rate–Distortion–Perception–Classification (RDPC) literature (`arXiv:2610.34697v1`, Blau & Michaeli / Salehkalaibar / Chen).
- **Ideal Data & Metrics**: Exact finite galleries (`Fashion-MNIST` / `CIFAR-10`), measuring minimum achievable factual error at fixed marginal & distortion, excess factual error of real conditional generators vs LP optimum, and gap vs Bayes classifier.

---

## `Blind-5` — Cross-Sender Correlated Stochastic-Rounding Coupling for Distributed 3D Stereo Pose Transmission (Layer 1+2 · Distributed Geometric Coding)
- **Phenomenon / Prediction**: Two synchronized cameras independently quantize 2D joint coordinates (`6` bits/coord, `288` bits/pose) via unbiased stochastic rounding using identical marginal intervals. Coupling their uniform dither variables positively (`u, u`) vs independently (`u, v`) vs negatively (`u, 1-u`) leaves each camera's marginal 2D bitrate and 2D MSE **100% identical**, yet is predicted to slash 3D triangulated depth error by canceling common horizontal quantization error in stereo disparity $d = x_L - x_R$.
- **Competing Explanations**:
  - `H1 (Geometric Disparity Cancellation)`: Positively coupled rounding (`u, u`) preserves cross-view disparity and lowers 3D depth MPJPE.
  - `H2 (Independent Evidence Accumulation / Phase-Mismatch Cancellation)`: Either independent/negative coupling wins via fusion noise averaging, OR common dither (`u, u`) only helps when fractional phases match and fails once camera baselines/epipolar geometry vary across real 3D poses.
- **Decisive Intervention**: Identical 2D poses, identical quantization step $\Delta$, identical marginal distortion; vary ONLY dither coupling `(u, u)` vs `(u, v)` vs `(u, 1-u)` across calibrated multi-view 3D poses (both projected GT and noisy 2D pose detections).
- **Lethal Baselines**: Standard deterministic nearest-grid rounding (Wait: deterministic rounding has HALF the variance $\Delta^2/12$ of unbiased stochastic rounding $\Delta^2/6$!! Does deterministic rounding crush ALL three stochastic couplings?!); elementary geometry-aware coordinate normalization / non-uniform disparity-aligned quantization.
- **Ideal Data & Metrics**: Calibrated multi-view 3D human pose (`CMU Panoptic` or open calibrated stereo 3D pose dataset), measuring unaligned 3D MPJPE, depth MAE, and 95th-percentile tail error.

---

## `Blind-6` — Contact-Mode Motion-Cone Boundaries for Robotic Manipulation Action Communication (Layer 1+2 · Cross-Domain Embodied Control)
- **Phenomenon / Prediction**: When transmitting compressed visuomotor action commands for planar pushing/manipulation, two action reconstructions with **identical Euclidean error** produce dramatically different manipulation outcomes if one crosses the physical sticking/sliding **motion-cone boundary** $\mathcal C(s) = \{v \mid A(s)v \ge 0\}$; precision allocation should track physical contact-mode margin $m(s, v)$.
- **Competing Explanations**:
  - `H1 (Contact-Mode Transition)`: Crossing the physical sticking/sliding boundary causes discontinuous excess task failure that moves whenever physical friction $\mu$ or contact position shifts.
  - `H2 (Smooth Control Sensitivity)`: Failure is explained purely by smooth local trajectory Jacobian sensitivity $\|J_v \Delta v\|$ rather than nonsmooth contact-mode boundaries.
- **Decisive Intervention**: At matched physical states, pair equal-magnitude, equal-smooth-Jacobian-error perturbations where one crosses the motion-cone boundary and the other stays inside; then experimentally vary friction $\mu$ or contact geometry so the physical cone boundary moves independently of the nominal action, checking whether excess failure tracks the shifted boundary in closed-loop rollouts.
- **Lethal Baselines**: Uniform scalar quantization; greedy bit allocation using local dynamics Jacobian; a **2-bit contact-mode flag + coarsely quantized action magnitude/direction**; predictive delta coding + FEC.
- **Ideal Data & Metrics**: `MIT MCube Planar Pushing` (physical measurements) + `Push-T` closed-loop simulator, measuring closed-loop task success / coverage and unintended contact-mode transitions at fixed bits/s.

---

## `Blind-7` — Combinatorial Forcing Sets for Multi-Object Video Identity Recovery Across Erasure Bursts (Layer 1+2 · Cross-Domain Video / Matching Theory)
- **Phenomenon / Prediction**: When a video receiver loses frames in an erasure burst and builds a bipartite candidate-association graph $G=(U,V,E)$ between pre- and post-outage detected objects, scenes with **identical object counts and identical local per-object entropy** (`1 bit/object`) can require radically different numbers of transmitted identity anchors (`1` for an 8-cycle vs `2` for two 4-cycles vs `4` for four 2-cycles) governed by the bipartite matching **forcing number** $f(G, M)$.
- **Competing Explanations**:
  - `H1 (Global Combinatorial Forcing)`: Strategically chosen anchor correspondences propagate globally through alternating cycles to uniquely force the full matching.
  - `H2 (Local Uncertainty Reduction / Direct Matching Indexing)`: Either local appearance uncertainty dominates in real videos (rare long alternating cycles), OR directly entropy-coding the index of the true perfect matching among all feasible matchings in $G$ (`log_2(#matchings)` bits!) beats transmitting explicit `(u, v)` anchor pairs once anchor-ID overhead is charged.
- **Decisive Intervention**: Controlled 8-object bipartite graphs matched on local degree=2 (`1` 8-cycle, `2` 4-cycles, `4` 2-cycles) PLUS real multi-object occlusion/erasure intervals from real video tracking (`DanceTrack` / `MOT`), charging every bit of graph synchronization + anchor IDs vs conditional feasible-matching index coding.
- **Lethal Baselines**: **Direct conditional permutation / feasible-matching index coding** (`1` bit for an 8-cycle with `2` matchings vs `2 * log_2(8) = 6` bits to transmit ONE anchor edge `(u, v)`!!); Hungarian matching + greedy uncertainty anchor selection.
- **Ideal Data & Metrics**: `DanceTrack` / multi-object tracking videos (video-level independent units), evaluating AssA, IDF1, and identity switches vs total serialized bits.
