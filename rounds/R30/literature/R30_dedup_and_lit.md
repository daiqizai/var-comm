# Round 30 Deduplication, Cross-Cycle Audit & Literature Verification (`R30-DEDUP`)

- **Cycle / Round**: Cycle 8 · Round 2 (`R30`: Cross-Domain Mechanism Migration from Outside Communications)
- **Clean-Room Inputs**: `16` independent cross-domain proposals from `R30-A` (`A1..A4`), `R30-B` (`B1..B4`), `R30-C` (`C1..C4`), and `R30-D` (`D1..D4`), generated via `agy-codex --effort xhigh --read-only --ephemeral` in isolated empty cleanrooms.
- **Literature Tools Used**: Rate-limited `literature-search-arxiv` (`>= 4 s` spacing; `.licenses/literature_search_arxiv_LICENSE.txt` recorded) + full-text HTML inspection of `6` key 2024–2026 arXiv papers (`2412.19587v1`, `2506.07339v2`, `2601.20130v1`, `2609.34172v1`, `2611.03192v1`, `2612.26750v1`).

---

## 1. Deduplication Against Complete R1–R29 History (`16 -> 7` Distinct Cross-Domain Candidates)

| Clean-Room ID | Source Discipline & Mechanism | Historical Overlap / Verdict | Action |
|---|---|---|---|
| `R30-A1` | Compiler program slicing -> pairwise complementarity $\Delta U = p(1-p)I_{ij}$ | **Direct overlap** with `R1-P4` (`CoSurvival`), `R22/R24-C1` (Law 22/24A), `R29-A4`. | **Deduped** |
| `R30-A3` | DP Matrix mechanism -> correlated rounding error covariance $w^\top \Sigma_e w$ | **Direct overlap** with `R29-A2`/`R29-D2` (deferred at `21/40` in `R29-REV`). | **Deduped** |
| `R30-C3` | Portfolio `CVaR` 3rd-order equal-1st/2nd-moment outages across 6 cameras | High conceptual overlap in channel construction with `R22/R24-C1` (3rd-order equal-1st/2nd-moment erasures); keep in backlog to maximize Cycle 8 freshness. | **Deferred (Channel Overlap)** |
| `R30-C4` | Active perception exploratory vs diagnostic first view under correlated uplink/downlink delays | Overlaps `R29-C4` (forward–reverse dependence) + `COIL/ALOI` turntable views (`Washington RGB-D`). | **Deferred (Overlap)** |
| `R30-A2` | Database anti-join Bloom-filter false omission in cooperative LiDAR (`OPV2V`) | Distinct, but requires heavy multi-GB `OPV2V` LiDAR + `OpenCOOD` PointPillar stack. | **Deferred (Footprint)** |
| `R30-A4` | Active sensing EC² 240-bit embedding-diff feedback on `ABO` 72-view products | Overlaps turntable multi-view `DINOv2` retrieval (`COIL`/`ALOI`). | **Deferred (Domain Diversity)** |
| `R30-B2` | Cognitive Bayesian causal inference for stale lip-sync audio-visual speech (`GRID`) | Distinct, but closely preceded by two speech rounds (`R27`, `R29-P1`) and requires flow-matching audiovisual training. | **Deferred (Modality Rotation)** |
| `R30-B3` | Selective classification / Learn-then-Test context-removal sensitivity on `PubTables-1M` | Overlaps `R19-P1` (`PubTabNet` tables) + requires training context-dropout AR table model. | **Deferred (Training Cost)** |
| `R30-D3` | Hybrid manipulation executable transition conditions (`robomimic`/`robosuite`) | Strong embodied angle, but shadowed by cleaner closed-loop `R30-C1` (`PushT` pretrained Diffusion Policy) and requires MuJoCo/`robosuite`. | **Deferred (Sim Stack)** |
| **`R30-D2`** | **Computational Neuroscience Signed Noise Cancellation** -> Joint packet-erasure cancellation ($d_i^\top d_j < 0$) at invariant input MSE (`PDEBench 1D Burgers`) | **100% Novel vs R1–R29** (scientific PDE modality + exact 105-pairing exhaustive test!). | **Selected -> `R30-Cand-1`** |
| **`R30-C2`** | **Bayesian Sequential Stopping** -> Equal-delivery, equal-marginal, equal-mean-first-arrival ($\mathbb{E}[T]=2$) hazard-shaped AI commitment (`Google Speech Commands`) | **100% Novel vs R1–R29** (hazard-shape reversal at identical mean arrival time; cached-prediction ultra-low cost!). | **Selected -> `R30-Cand-2`** |
| **`R30-C1`** | **Operations Research Perishable Inventory** -> Equal-mean replenishment interval (`L=4` vs `L∈{2,6}`) reversing action-chunk horizon vs precision (`LeRobot PushT`) | **100% Novel vs R1–R29** (closed-loop receding-horizon robot control). | **Selected -> `R30-Cand-3`** |
| **`R30-B1`** | **Econometric Partial Identification (Manski)** -> Bit-identical erased VQ counterfactuals + 1-token Evidence vs Placebo Restoration separating ambiguity from prior domination | **100% Novel vs R1–R29** (sharp causal identification methodology for generative hallucination). | **Selected -> `R30-Cand-4`** |
| **`R30-B4`** | **Bayesian Experimental Design (EVSI)** -> Task-conditioned 1-bit edge acquisition in masked generative road graphs (`SpaceNet 3` / road lattices) | **Novel vs R1–R29**, **BUT closely shadowed by Sep 2026 `GPARA` (`2609.34172v1`)** — exposed explicitly to blind review! | **Selected -> `R30-Cand-5`** |
| **`R30-D1`** | **Scientific Instrumentation (IceCube HitSpool)** -> Retrospective triggered refinement of buffered past EEG segments (`CHB-MIT Scalp EEG`) | **100% Novel vs R1–R29** (physiological EEG modality + payload randomization separating waveform value vs trigger leakage). | **Selected -> `R30-Cand-6`** |
| **`R30-D4`** | **Distributed Systems (CALM Theorem)** -> Logical monotonicity (`ANY` vs `EXACTLY-ONE`) reversing sharded agent tool retransmission (`AppWorld` / sharded DB) | **100% Novel vs R1–R29** (high-risk low-cost distributed-systems -> agentic comm). | **Selected -> `R30-Cand-7`** |

---

## 2. Prior-Art & Full-Text Verification (`R30-Cand-1 .. R30-Cand-7`)

### `R30-Cand-1` (`R30-D2` · L1+L2 · Signed Error Cancellation in Scientific PDE Packetization)
- **Closest Prior Works**:
  1. Hu, Zylberberg & Shea-Brown, *"Sign Rules and Synaptic Architecture of Correlated Variability"* (PLoS Comp Biol 2014; originating neuroscience mechanism).
  2. *"Transmission Factors for Lossy Compression of PDE Training Data: Measuring What Reaches a Trained Operator"* — [arXiv:2610.06095v3](https://arxiv.org/abs/2610.06095v3) (`Preprint, Oct 2026`; **abstract/title verified**). Measures lossy compression effects on PDE operator training.
  3. *"Error Bounds Choose the Representation in Scientific Data Compression"* — [arXiv:2612.40040v1](https://arxiv.org/abs/2612.40040v1) (`Preprint, Dec 2026`; **abstract/title verified**). Optimizes pointwise scientific error bounds.
- **Substantive Difference**: Existing scientific lossy compression optimizes pointwise/spectral storage error bounds; none studies **packetization pairing of orthogonal residual groups under packet erasure** where expected input-field $L_2$ MSE is **strictly invariant across all `105` pairings**, yet pairing groups with opposing downstream PDE forecast sensitivities ($d_i^\top d_j < 0$) cancels forecast error!
- **Strongest Comparable Baseline**: Fixed Haar/DCT transform + unsigned energy-balancing pairing + random pairing + independent single-group erasures (negative control breaking cancellation).

### `R30-Cand-2` (`R30-C2` · L2 · Hazard-Shaped Bayesian Optimal Stopping at Equal Mean Arrival Time)
- **Closest Prior Works**:
  1. Devoto et al., *"Goal-oriented Communications based on Recursive Early Exit Neural Networks"* — [arXiv:2412.19587v1](https://arxiv.org/abs/2412.19587v1) (`Preprint, Dec 2024`; **full-text HTML verified**). Uses RL to manage early-exit points and computation splitting under varying wireless SNR.
  2. *"DistrEE: Distributed Early Exit of Deep Neural Network Inference on Edge Devices"* — [arXiv:2502.15735v1](https://arxiv.org/abs/2502.15735v1) (`Preprint, Feb 2025`; **abstract verified**). Optimizes distributed early exit latency/accuracy.
- **Substantive Difference**: Prior edge early-exit papers adapt to mean wireless SNR/throughput. `R30-Cand-2` constructs two channels matching **delivery rate (`0.50`), every individual slot marginal (`0.50`), AND mean time to first delivery ($\mathbb{E}[T]=2.0$)**, yet reversing optimal commitment (`wait <= 2 slots: +0.083c` vs `commit immediately: 0 > -0.550c`) purely via conditional arrival hazard shape.
- **Strongest Comparable Baseline**: Confidence-only threshold, confidence + mean-arrival-time controller, exact dynamic-programming table using empirical arrival hazard + calibrated gain $g$, and shuffled-CSI control.

### `R30-Cand-3` (`R30-C1` · L2 · Perishable Action Inventory for Remote Receding-Horizon Control)
- **Closest Prior Works**:
  1. Black et al., *"Real-Time Execution of Action Chunking Flow Policies (RTC)"* — [arXiv:2506.07339v2](https://arxiv.org/abs/2506.07339v2) (`Preprint, Jun 2025`; **full-text HTML verified**). Asynchronous real-time chunking via inference-time inpainting under fixed compute delay.
  2. Wang et al., *"Real-Time Robot Execution with Masked Action Chunking (REMAC)"* — [arXiv:2601.20130v1](https://arxiv.org/abs/2601.20130v1) (`Preprint, Jan 2026`; **full-text HTML verified**). Learns masked action chunking for asynchronous inference delay.
- **Substantive Difference**: RTC and REMAC address smooth chunk execution under compute latency at full bit precision; neither addresses **fixed payload bit-budget allocation between chunk horizon length and near-term quantization precision** reversing under equal-mean replenishment intervals (`L=4` vs `L∈{2,6}`).
- **Strongest Comparable Baseline**: Classical survival-weighted greedy marginal bit allocator, fixed learned trajectory spline/autoencoder, and shuffled-CSI control.

### `R30-Cand-4` (`R30-B1` · L1 · Econometric Partial Identification of Generative Hallucination)
- **Closest Prior Works**:
  1. Manski (2004, IJAR) & *"Consistency of Neural Causal Partial Identification"* — [arXiv:2405.15673v3](https://arxiv.org/abs/2405.15673v3) (`Preprint, May 2024`; **abstract verified**). Partial identification for causal treatment effects.
- **Substantive Difference**: Translates partial identification into bit-exact counterfactual image pairs whose surviving erased VQ tokens are identical (`<= 50%` Bayes ceiling), then compares `1`-token Evidence Restoration vs `1`-token Placebo Restoration at fixed bit count against a lightweight direct classifier to separate irreducible information loss (`H1`) from avoidable generative prior domination (`H2`).
- **Strongest Comparable Baseline**: Lightweight discriminative classifier directly on surviving VQ indices without generative prior.

### `R30-Cand-5` (`R30-B4` · L1+L2 · EVSI Task-Conditioned Edge Acquisition in Generative Road Graphs)
- **Closest Prior Works**:
  1. Chen, Wang, Zhang, Guo, Chen & Zhang (HKUST / CUHK-SZ), *"GPARA: Graph-Posterior-Aligned Refinement and Active Acquisition for Grounding Diffusion Priors"* — [arXiv:2609.34172v1](https://arxiv.org/abs/2609.34172v1) (`Preprint, Sep 2026`; **full-text HTML verified**). **SUBSTANTIAL PRIOR-ART OVERLAP**: learns a graph surrogate over prediction residuals for active measurement acquisition with frozen diffusion priors, relating weighted posterior-risk reduction to one-step refinement benefit!
- **Substantive Difference / Risk**: `R30-Cand-5` changes ONLY the downstream discrete routing query (OD pair) on a frozen posterior graph to test task-conditioned EVSI query switching vs entropy/MAP-path, but **`2609.34172v1` (GPARA)** already occupies much of the frozen-generative-prior active acquisition space. Flagged explicitly for hostile review!

### `R30-Cand-6` (`R30-D1` · L1+L2 · Retrospective Triggered Semantic Transmission for Physiological Event Onset)
- **Closest Prior Works**:
  1. *"C²SP-Net: Joint Compression and Classification Network for Epilepsy Seizure Prediction"* — [arXiv:2110.13674v2](https://arxiv.org/abs/2110.13674v2) (`Preprint/Published 2021`; **abstract verified**). Joint forward compression + seizure classification without retrospective past-buffer repair.
  2. IceCube HitSpool Documentation (scientific instrumentation precedent).
- **Substantive Difference**: Tests whether spending future channel packets to retroactively refine *past buffered EEG seconds* improves onset localization beyond forward-only streaming AND uses payload randomization at fixed trigger timestamps to separate genuine retrospective waveform information (`H1`) from implicit detector trigger leakage (`H2`).
- **Strongest Comparable Baseline**: Direct transmission of quantized local seizure probability, onset offset, and confidence from the same local detector + ordinary retransmission.

### `R30-Cand-7` (`R30-D4` · L2 · CALM Logical Monotonicity for Sharded Agent Tool Retransmission)
- **Closest Prior Works**:
  1. Hellerstein & Alvaro, *"Keeping CALM: When Distributed Consistency is Easy"* — [arXiv:1901.01930](https://arxiv.org/abs/1901.01930) (CACM 2020; originating distributed-systems theorem).
  2. Malkani, *"Silent Failures in Tool-Using LLM Agents"* — [arXiv:2612.26750v1](https://arxiv.org/abs/2612.26750v1) (`Preprint, Dec 2026`; **full-text HTML verified**). Measures silent LLM failures under irrelevant search tool outputs (`33.9%` silent answers, `78%` wrong).
  3. Anand & Singh, *"Verification Allocation in Stylized LLM Agent Pipelines under Hidden Tool Degradation"* — [arXiv:2611.03192v1](https://arxiv.org/abs/2611.03192v1) (`Preprint, Nov 2026`; **full-text HTML verified**). Mean-field verification allocation under hidden tool corruption.
- **Substantive Difference**: Prior 2026 LLM-agent failure papers measure passive failure rates or homogeneous pipeline verification; none migrates CALM logical monotonicity (`ANY` existential vs `EXACTLY-ONE` non-monotone uniqueness) to reverse packet retransmission priority across identical missing shards. High baseline risk because a 3-line symbolic rule already captures binary `ANY`/`EXACTLY-ONE`.
