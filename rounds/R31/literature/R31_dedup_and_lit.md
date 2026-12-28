# Round 31 Deduplication, Historical Overlap & Prior-Art Verification (`R31-DEDUP`)

- **Cycle / Round**: Cycle 8 · Round 3 (`R31`: Overturning Common Intuitions — Counterexamples & Anomalies)
- **Clean-Room Inputs**: `12` independent counterexample proposals from `R31-A` (`A1..A3`), `R31-B` (`B1..B3`), `R31-C` (`C1..C3`), and `R31-D` (`D1..D3`), generated via `agy-codex --effort xhigh --read-only --ephemeral` in four strictly empty cleanrooms.
- **Literature Tools Used**: Rate-limited `literature-search-arxiv` (`>= 4 s` spacing; `.licenses/literature_search_arxiv_LICENSE.txt` recorded) + full-text HTML verification of `5` key arXiv papers (`2604.02560v1`, `2606.12232v2`, `2503.00307v4`, `2510.22288v1`, `2206.06973v2`) plus verified metadata/abstracts of `2012.03808v3`, `2604.15107v2`, `2602.11084v2`, `2602.13556v1`.
- **Public Dataset Live-Endpoint Audit (Metadata Only, 0 B Downloaded)**:
  - `FEVER` (`https://fever.ai/download/fever/train.jsonl`): **LIVE `HTTP/2 200`** (`33.0 MB`), HF `fever/fever` live (`3` siblings).
  - `CLEVR` annotations (`https://dl.fbaipublicfiles.com/clevr/CLEVR_v1.0_no_images.zip`): **LIVE `HTTP/2 200`** (`89.4 MB`, `accept-ranges: bytes`).
  - `IMDb` (`https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz`): **LIVE `HTTP 200`**.
  - `EuRoC MAV` (`robotics.ethz.ch` primary link): **`HTTP 502 Bad Gateway`** (alternative mirror needed if selected).
  - `LFAV` (`gewu-lab/LFAV` on HF): **Unauthorized / gated (`401`)** (alternative open audiovisual benchmark needed if selected).

---

## 1. Deduplication Against Complete R1–R30 History (`12 -> 7` Candidates for Blind Review)

| Clean-Room ID | Counterexample & Dogma Overturned | Historical Overlap & Screening Verdict | Action |
|---|---|---|---|
| `R31-A1` | Harmful refinement bit ($z^\top K z \ge 0$ simplex convexity for posterior-sampled ECG timing) | Closely shares posterior-sampling vs deterministic-Bayes-optimal family with `R3-P1` (`0/36` natural prevalence; deterministic midpoint achieves 100%). | **Deduped / Deferred** |
| `R31-B3` | Posterior matching increases severe opposite-extreme risk for $L > 4$ ($\operatorname{Var}(a_y)-\operatorname{Var}(m_y)$) | Same posterior-sampling vs deterministic-posterior-mean family as `R3-P1` & `R31-A1` (posterior mean gives 0 severe error). | **Deduped / Deferred** |
| `R31-A2` | Staggered asymmetric 1-bit quantizers beat shared optimal quantizer on $X>Y$ (`UCI Balance Scale`) | Novel vs R1–R30, but author already falsified balanced-accuracy objective (`58.66%` vs `69.44%`), and classical distributed computation quantization (Misra–Goyal–Varshney 2011) is direct prior art. | **Deferred** |
| `R31-C2` | Obsolete ACK ($I(U;W)=0$) beats perfect forecast ACK ($I(V;W)=1$) (`Speech Commands`) | Partially adjacent to `R29-P2` (forward–feedback correlation) AND author already identified lethal `1`-bit `ACK parity F = U ⊕ V` attaining the optimum in both channels. | **Deferred** |
| `R31-D3` | Zero-MI first question $I(Y;J)=0$ switches optimal query order at $s=0.50$ (`Cricsheet`) | Textbook myopic-MI failure for 2-step multiplexer $Y=X_J$ (`R30-Cand-5` EVSI family) + killed by server-side join (`98%`). | **Deferred** |
| **`R31-B2`** | **One perfect parallel denoising sweep flips compositional semantic majority despite exact token marginals (`0.7`) & 100% consistency filtering (`CLEVR`)** | **100% Novel vs R1–R30**; directly hits parallel masked discrete diffusion / `VAR` / `MaskGIT` semantic receivers! | **Selected -> `R31-Cand-3` (`Blind-1`)** |
| **`R31-A3`** | **Shapley importance estimation paradox: exact Shapley converges to `50%` (`0%` complete pairs) while noisy 1-perm Shapley gets `66%` (`FEVER`)** | **100% Novel vs R1–R30**; survives Bayes-optimal receiver decoding; `FEVER` live (`33 MB`, pure CPU)! | **Selected -> `R31-Cand-1` (`Blind-2`)** |
| **`R31-C3`** | **3rd-order additive noise reverses unanimity vs disagreement abstention at identical marginals, pairwise stats, capacity, vote histogram, & forced-choice error (`IMDb`)** | Adjacent to `R22` (3rd-order erasure coupling) & `R3-P2/R4-C1` (abstention), but newly matches forced-choice accuracy AND gives hard decoder true CSI. | **Selected -> `R31-Cand-5` (`Blind-3`)** |
| **`R31-D2`** | **Zero-individual-reconstruction (`50%` BER) distributed transition codec beats raw (`0.725%` vs `1.667%`) on audiovisual disagreement; collapses under permutation (`2.69%`)** | **100% Novel vs R1–R30**, **but directly shadowed by Körner–Marton (1979) / `2206.06973v2` + `LFAV` 401** — exposed to blind review! | **Selected -> `R31-Cand-7` (`Blind-4`)** |
| **`R31-C1`** | **Joint erasure structure forces optimal encoder to put LESS important feature on most reliable path `(0.6, 0.5, 0.5)` at identical delivered-count distribution (`COCO`)** | Adjacent to `R22` equal-moment erasure family; exact UEP placement reversal beating all `4,096` fixed codes (`0.20` vs `0.35`) & adaptive MDS (`0.25`). | **Selected -> `R31-Cand-4` (`Blind-5`)** |
| **`R31-D1`** | **Two strictly older, individually inferior 1-bit observations beat two fresh observations (`-15.8%` MSE) with delivery-correlation crossover $q=0.746$ (`EuRoC MAV`)** | **100% Novel vs R1–R30** (embodied velocity-observability vs AoI dogma); flagged differential-coding baseline (`0.363`) + ETH `502`. | **Selected -> `R31-Cand-6` (`Blind-6`)** |
| **`R31-B1`** | **Lossless change of coordinates ($V=\log U$) reverses Best-of-$K$ likelihood factual error (`44.97% -> 20.00%`) on identical candidates (`COCO`)** | **100% Novel vs R1–R30**, **but directly shadowed by Le Lan & Dinh (`2012.03808v3`)** — exposed explicitly to blind review! | **Selected -> `R31-Cand-2` (`Blind-7`)** |

---

## 2. Verified Prior Art & Substantive Differences (`Blind-1 .. Blind-7`)

### `Blind-1` (`R31-B2` · L1 · Parallel Masked-Token Refinement Majority Inversion)
- **Verified Closest Works**:
  1. Wang et al., *"Remasking Discrete Diffusion Models with Inference-Time Scaling (ReMDM)"* — [arXiv:2503.00307v4](https://arxiv.org/abs/2503.00307v4) (`Preprint, Mar 2025`; **full-text HTML verified**). Theorem 3.1 proves marginal-preserving non-Markovian remasking for inference-time scaling.
  2. *"Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models"* — [arXiv:2604.02560v1](https://arxiv.org/abs/2604.02560v1) (`Preprint, Apr 2026`; **full-text HTML verified**). Theorem 4.2 bounds parallel decoding joint TV error $\mathrm{TV}(P_\theta(Y_S|X,Y_U), Q_\theta(Y_S|X,Y_U)) \le \tau$ via learned dependency predictors.
  3. *"Re-evaluating Confidence Remasking in Masked Diffusion Language Models"* — [arXiv:2606.12232v2](https://arxiv.org/abs/2606.12232v2) (`Preprint, Jun 2026`; **full-text HTML verified**). Empirical study of WINO remasking "flip-flops" and cascading dependencies.
- **Substantive Difference**: Prior 2025–2026 masked-diffusion papers study forward-generation speed/perplexity tradeoffs or heuristic confidence remasking. `Blind-1` constructs an exact **posterior-initialized semantic-communication counterexample** where **exact full conditionals** + **exact preserved token marginals (`0.7`)** + **100% channel-consistency filtering** STILL invert a compositional majority answer (`40% -> 60%` error) in a single simultaneous sweep, isolated via stale-vs-fresh (parallel vs Gibbs) updates at matched compute.
- **Strongest Baseline**: Direct Boolean posterior lookup $P(A\oplus B=1 \mid Y)$; sequential Gibbs conditioning at identical compute.

### `Blind-2` (`R31-A3` · L1 · Shapley Importance Estimation Paradox on Evidence Graphs)
- **Verified Closest Works**:
  1. *"MinShap: A Shapley-Based Framework for Feature Redundancy"* — [arXiv:2604.15107v2](https://arxiv.org/abs/2604.15107v2) (`Preprint, Apr 2026`; **abstract verified**). Critiques Shapley values for assigning positive weight to *redundant* features; aggregates via minimum conditional importance.
  2. *"GRASP: group-Shapley feature selection for patients"* — [arXiv:2602.11084v2](https://arxiv.org/abs/2602.11084v2) (`Preprint, Feb 2026`; **abstract verified**). Uses group-$L_{21}$ regularization to remove redundant Shapley features.
  3. Rozemberczki et al., *"The Shapley Value in Machine Learning"* — [arXiv:2202.05594v2](https://arxiv.org/abs/2202.05594v2) (`Survey 2022`; **abstract verified**).
- **Substantive Difference**: Existing Shapley selection critiques target *redundancy* (picking duplicates). `Blind-2` targets **disjoint multi-alternative complementarity**: exact Shapley values pick two incompatible hubs from distinct proof sets (`0%` complete evidence, `50%` factual accuracy), so **reducing Shapley Monte Carlo estimation error monotonically worsens factual communication** (1-permutation noisy Shapley gets `66%` accuracy)!
- **Strongest Baseline**: Shortest-complete-evidence-set / greedy submodular/hypergraph cover; lexical entity-join baseline without gold graphs.

### `Blind-3` (`R31-C3` · L2 · 3rd-Order Additive Noise Reversing Unanimity vs Disagreement Abstention)
- **Verified Closest Works**:
  1. Prior R22/R24-C1 (3rd-order equal-1st/2nd-moment erasure coupling on multi-view retrieval) & R3-P2/R4-C1 (credible-disagreement abstention — internal lineage noted transparently).
  2. *"What Does Disagreement Mean? A Semantic Identifiability Frontier for Pairwise Preference Learning"* — [arXiv:2610.20450v1](https://arxiv.org/abs/2610.20450v1) (`Preprint, Oct 2026`; **abstract verified**). Studies annotator disagreement identifiability, not channel-noise-induced unanimity distrust.
- **Substantive Difference**: Matches marginal error, pairwise noise, channel capacity, observed vote histograms, AND optimal forced-choice accuracy (`1/4`), giving the hard decoder true CSI while forcing the abstention gate alone to flip (`abstain 000/111`, `accept 001/110`).
- **Strongest Baseline**: Exact 8-word Bayesian lookup table with cost-sensitive threshold (`0.15625` optimal).

### `Blind-4` (`R31-D2` · L1+L2 · Distributed Relational Transition Coding for Audiovisual Disagreement)
- **Verified Closest Works**:
  1. Körner & Marton (IEEE TIT 1979, *"How to encode the modulo-two sum of binary sources"* — classic foundational theorem) & Adikari & Draper, *"Two-terminal source coding with common sum reconstruction"* — [arXiv:2206.06973v2](https://arxiv.org/abs/2206.06973v2) (`Preprint, Sep 2022`; **full-text HTML verified**, lossy Körner–Marton linear/dithered schemes).
  2. `OmniPack` ([arXiv:2608.03812v1](https://arxiv.org/abs/2608.03812v1), Aug 2026) & `OmniFocus` ([arXiv:2607.03050v1](https://arxiv.org/abs/2607.03050v1), Jul 2026; **abstracts verified**) — multimodal token compression without distributed modulo-sum coding.
- **Substantive Difference / Risk**: Direct finite-blocklength application of Körner–Marton linear-parity coding to audiovisual event disagreement (`50%` per-modality BER -> `0.725%` disagreement BER); directly threatened by classical Körner–Marton novelty overlap + 4-bit run-length baseline + `LFAV` HF endpoint `401`.

### `Blind-5` (`R31-C1` · L2 · Joint Erasure Structure Reversing UEP Feature Placement on Best Path)
- **Verified Closest Works**:
  1. *"Discrete-Space Generative AI Pipeline for Semantic Transmission of Signals (Discernment)"* — [arXiv:2602.13556v1](https://arxiv.org/abs/2602.13556v1) (`Preprint, Feb 2026`; **abstract verified**). Switches AR vs diffusion decoders by erasure pattern.
  2. Classical Unequal Error Protection (UEP) & `R22` equal-moment erasure family.
- **Substantive Difference / Risk**: Matches both marginal reliabilities `(0.6, 0.5, 0.5)` and delivered-count distribution `(0.4, 0.6)` yet reverses optimal placement of the `2×` more important feature off path 1 (`(B, A, A)` vs `(A, B, A⊕B)`); threatened by classical 4,096-entry lookup table and fungible control-bit collapse.

### `Blind-6` (`R31-D1` · L2 · Stale Observations Outperforming Fresh Observations at Correlated Delivery)
- **Verified Closest Works**:
  1. *"Optimal Sampling and Scheduling for Remote Fusion Estimation of Correlated Wiener Processes"* — [arXiv:2510.22288v1](https://arxiv.org/abs/2510.22288v1) (`Preprint, Oct 2025`; **full-text HTML verified**). Proves "Maximum Age First Scheduling is All You Need" and "Age-Optimal Sampling is All You Need" for first-order correlated Wiener processes.
  2. `AoI-FusionNet` ([arXiv:2603.12849v1](https://arxiv.org/abs/2603.12849v1), Mar 2026; **abstract verified**).
- **Substantive Difference / Risk**: Directly contradicts AoI monotonicity on second-order (position + velocity) 1-bit quantized motion (`-15.8%` MSE, delivery correlation crossover `q = 0.74595`), but faces lethal differential-encoder baseline `(sign(X), sign(V))` (`0.363` MSE) + `EuRoC MAV` primary ETH URL `502`.

### `Blind-7` (`R31-B1` · L1 · Coordinate-Transformation Jacobian Bias in Best-of-$K$ Likelihood Ranking)
- **Verified Closest Works**:
  1. Le Lan & Dinh, *"Perfect density models cannot guarantee anomaly detection"* — [arXiv:2012.03808v3](https://arxiv.org/abs/2012.03808v3) (`Dec 2020 / Entropy 2021`; **abstract verified**). **DIRECT PRIOR-ART OVERLAP**: proves continuous density values and rankings reverse arbitrarily under invertible reparameterizations even for exact density models.
  2. `StAD` ([arXiv:2605.16486v1](https://arxiv.org/abs/2605.16486v1), May 2026) & `GenPO++` ([arXiv:2606.06967v1](https://arxiv.org/abs/2606.06967v1), Jun 2026; **abstracts verified**).
- **Substantive Difference / Risk**: Direct translation of Le Lan & Dinh's reparameterization theorem from OOD detection to Best-of-$K$ likelihood reranking in generative receivers (`44.97% -> 20.00%`); threatened by both direct prior-art overlap and marginal category decoding (`20%` coordinate-invariant).
