# Round 26 (Cycle 7 · R2: Cross-Domain Mechanism Transfer) — Anonymized Double-Blind Review Dossier (`Blind-1`..`Blind-7`)

> All proposer identities, internal names, and initial rankings have been stripped. Each candidate is imported from outside wireless/communication engineering. Attack every single candidate ruthlessly on: (a) algebraic/classic baseline crushes (uniform quantization, equal-byte higher-FPS downscaling, compute-matched generalist/universal models, contingent query trees, exact lattice constrained inference, multistart), (b) literature preemption (note full-text verified `arXiv:2609.36441v1` and abstract-verified `2603.29862v2`), (c) genuine real-data & real-model feasibility within `<= 15.0` A800 GPU-min or `<= 15.0` single-thread CPU-min, and (d) strict `0/18` locked confirmation holdouts (`+ 0/128` reserved COCO confirmation filenames). You are explicitly authorized to **KILL ALL 7** if none clears a high PhD bar!

---

## `Blind-1` — Breaking Temporal Aliasing Through Astronomical Observation Scheduling (Observational Astronomy -> Video, Layer 1)
- **Mechanism & Prediction**: Borrow irregular astronomical observing cadences (Lomb–Scargle periodogram alias suppression) for bandwidth-limited streaming repetitive-action video (`4` packets/s × `4 KiB` = `16 KiB/s`). Two deterministic `24 fps` schedules — Schedule A `[4,8,4,8,4,8]` vs Schedule B `[4,4,4,8,8,8]` — have **EXACTLY identical packet count, gap histogram (`{4, 8}`), average rate, and max gap**, yet different spectral windows. Receiver extracts frozen `DINOv2` embeddings and runs timestamp-aware spectral periodicity estimation.
- **Competing Explanations**: `H1` (spectral window alias suppression matches frequency-specific crossover across playback speeds) vs `H2` (local motion preservation from occasional `4`-frame pairs; A and B should perform identically).
- **Lethal Baselines**: **Uniform low-resolution video at higher FPS under the EXACT SAME `16 KiB/s` byte budget** (e.g. `12 fps @ 1.33 KiB/frame` or `24 fps @ 680 B/frame` — does shrinking spatial resolution to avoid Nyquist aliasing completely crush irregular sampling?!); **sender-side 1D scalar motion-energy / frame-diff curve** (`24` floats/s = `48` bytes/s = `0.3%` of budget!); random stratified jitter.
- **Data**: `RepCount-A` / `Countix` (real repetitive action videos; check local availability/download size!).

---

## `Blind-2` — Bayesian Team Games for Distributed AI Specialist Assignment Under Exact-2-of-4 Correlated Multicast (Bayesian Team Theory -> Layer 2 Channel-Adaptive AI)
- **Mechanism & Prediction**: `4` distributed AI workers receive the same observation over a correlated erasure multicast channel where **EXACTLY `2` of `4` workers ALWAYS succeed** (`|S| ≡ 2`) and **EVERY worker has marginal reliability `p = 0.50`**. Define the 3 pair-matching partitions $M_1=\{12,34\}, M_2=\{13,24\}, M_3=\{14,23\}$. Regime $X$ uses $(0.10, 0.45, 0.45)$; Regime $Y$ uses $(0.45, 0.10, 0.45)$. Each worker has fixed compute budget to run ONE specialist (`A` or `B`) without post-reception coordination. Flipping `AABB` (`95%` on $X$, `77.5%` on $Y$) vs `ABAB` (`77.5%` on $X$, `95%` on $Y$) yields **`+8.75 pp`** over the best fixed assignment (`86.25%`) at identical worker marginals, identical exact reception count (`2`), identical bytes, and identical total FLOPs!
- **4-Part Contract**: Coordinator observes historical joint reception masks (causal, before current slot); assigns specialist `A` or `B` to each worker before reception; wrong assignment causes both surviving workers to run the same specialist (`AA` or `BB`) leaving the other domain uncovered.
- **Competing Explanations**: `H1` (joint pair-participation topology governs optimal distributed AI expertise placement) vs `H2` (compute-matched universal/generalist model, MoE, or fixed balanced assignment captures all achievable utility).
- **Lethal Baselines**: **Compute-matched universal/generalist AI model** running identically at every worker (so ANY surviving pair covers ALL domains — when does specialist separation strictly beat a compute-matched generalist on REAL frozen vision/audio/text tasks?!); equal-byte RS/MDS multicast; causal empirical pair-frequency plug-in + exhaustive 16-assignment search; shuffled historical condition control.
- **Data**: Multi-domain real images (`COCO2017` unlocked dev or `CIFAR-100` / `ImageNet` disjoint superclasses) or real audio/vision tasks with genuinely compute-matched small specialists vs compute-matched generalist (exact FLOPs & parameter parity!).

---

## `Blind-3` — Feedback-Coupled Bayesian Active Learning / Sequential Experimental Design (Sequential Design -> Layer 2 Channel-Adaptive AI)
- **Mechanism & Prediction**: Edge learner selects `2` annotation/feature queries sequentially. First uplink has marginal reliability `0.50`, return feedback link has marginal reliability `0.50`, second uplink is reliable. Change ONLY conditional timely-feedback probability $q = P(\text{return} \mid \text{first uplink}) = 0.90$ (`Coupled`) vs `0.10` (`Anticoupled`). On a 4-hypothesis ordinal model with unequal error weights `(0.45, 0.10, 0.45)`, optimal first query flips from balanced branching (`Middle`, risk `0.0744` vs `0.0813`) under `Coupled` to immediately valuable (`Extreme`, risk `0.0813` vs `0.1194`) under `Anticoupled`!
- **4-Part Contract**: Edge observes unlabeled pool & historical `(uplink, timely_return)` pairs (causal, before query 1); picks query 1 before channel outcomes, query 2 using only arrived feedback; wrong query 1 wastes the 2-query budget.
- **Competing Explanations**: `H1` (forward-return coupling shifts optimal initial query between adaptive-branching vs robust-nonadaptive) vs `H2` (marginal reliability, nonadaptive batch selection, or compact contingent query-tree delegation suffices).
- **Lethal Baselines**: **Sending a compact contingent query tree / 2-step lookup** (if query candidates are shared, sending 3 indices = ~30 bits lets the remote annotator execute branching locally with ZERO return-link dependence!); equal-byte RS/interleaving; best fixed query pair; causal empirical $\hat q$ plug-in.
- **Data**: `MovieLens` user preference elicitation (public, lightweight) or real multi-label / preference benchmark.

---

## `Blind-4` — Minimal-Conflict Repair for Generative Document Receivers (Automated Program Repair -> Documents, Layer 1)
- **Mechanism & Prediction**: Import model-based diagnosis (hitting sets / minimal conflicting field subsets) to corrupted structured documents (`CORD` receipts with verified arithmetic constraints `qty × price = subtotal`, `sum = total`): localize minimal conflicting fields and reopen ONLY implicated visual tokens for observation-conditioned regeneration.
- **Competing Explanations**: `H1` (sparse localized field error propagates contradictions; minimal-conflict localization repairs the true corrupted field with low collateral damage) vs `H2` (generic arithmetic/schema constrained decoding or low-confidence OCR token replacement suffices).
- **Lethal Baselines**: **Exact likelihood-weighted candidate-lattice constrained inference** (given top-K OCR numeric candidates per field on a 5–10-line receipt, exact dynamic programming / branch-and-bound finds the global MAP arithmetically consistent receipt in milliseconds!); simple low-confidence token repair; single-pass ROI crop (Law 19!).
- **Data**: `CORD` receipts (note: check R1 historical use of `CORD-v2` to avoid overlap!).

---

## `Blind-5` — Bayesian Causal Binding for Multimodal Receivers (Multisensory Psychophysics -> Multimodal, Layer 1+2)
- **Mechanism & Prediction**: Marginalize over common-cause (`C=1`) vs separate-cause (`C=0`) hypotheses before fusing two modalities (e.g., spoken digit + handwritten digit) under packet misassociation, temporal displacement, and asymmetric corruption.
- **Competing Explanations**: `H1` (explicit causal-binding latent variable reduces cross-modal factual substitution) vs `H2` (calibrated reliability-weighted fusion gate receiving the same correspondence cue matches performance).
- **Closest Literature (PREEMPTION ALERT)**: **`arXiv:2609.36441v1` (2026-09-29, FULL TEXT VERIFIED)** already implements plug-and-play Körding Bayesian causal inference common-cause gating on top of frozen audio and visual models without joint retraining!
- **Lethal Baselines**: Learned/calibrated 2-parameter fusion gate fed unimodal log-probs + correspondence cue; `2609.36441v1` direct preemption.

---

## `Blind-6` — Collision-Sensitive Semantic Precision Allocation via Saltation Matrices (Hybrid Dynamical Systems -> Simulation Coding, Layer 1)
- **Mechanism & Prediction**: Compress `32` moving rigid spheres (`192` scalar position/velocity components) within `10` packets × `32` bytes = **`2,560` bits** (`20` framing bytes = `160` bits -> `2,400` payload bits): encode all `192` components at `10` bits (`1,920` bits) + `30` saltation-selected refinements × (`8`-bit address + `8`-bit value = `480` bits). Claims saltation-matrix collision-time sensitivity beats smooth adjoints.
- **Competing Explanations**: `H1` (event-time collision cascade amplification drives bit importance) vs `H2` (smooth velocity/proximity sensitivity or uniform quantization without address overhead suffices).
- **Lethal Baselines**: **ZERO-ADDRESS uniform `12`-bit quantization (`192 × 12 = 2,304 < 2,400` payload bits — STILL `96` bits left over, giving `13` bits to half the components with ZERO address waste!!)**; finite-difference greedy forward simulation; `arXiv:2603.29862v2` (*Salted Fisher Information for Hybrid Systems*, Mar 2026).
- **Data**: Pure synthetic 32-sphere rigid-body collision simulator (zero real-world dataset!).

---

## `Blind-7` — Hysteresis Detection in Iterative Generative Decoding (Nonlinear Dynamical Systems -> Video/Iterative Receivers, Layer 1)
- **Mechanism & Prediction**: Iterative video receivers exhibit semantic hysteresis (multistable basin trapping) during progressive evidence integration; running forward vs reverse evidence-weight sweeps separates true basin trapping (`H1`) from finite-iteration under-convergence (`H2`), enabling selective object restart.
- **Lethal Baselines**: Equal-compute extra iterations; **equal-compute unconditional multistart**; Bayesian identity smoothing; requires `Kubric MOVi` + an iterative video tracking/decoding receiver (check local availability!).
