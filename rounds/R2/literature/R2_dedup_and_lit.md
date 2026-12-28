# Round 2 — Phase 2: Deduplication, Full-Text Literature Audit, and External Dataset Evaluation

- **Date:** 2026-12-27
- **Round 2 Theme:** Cross-domain mechanism transfer from outside communications (speculative execution/sampling, psychoacoustics/pragmatics/MOT smoothing, conformal/set-valued risk control/e-processes, Blackwell experiments/streaming sketches/causal coupling), switching modalities and hypotheses after Round 1's 0/4 survival.
- **Skills & Sources Used:** `literature-search-arxiv` (`search_arxiv.py`, `download_paper.py`) and `literature-search-openalex` (`openalex_cli.py`). Full-text HTML verified locally in `rounds/R2/literature/papers/` for 8 arXiv preprints: `2612.38546v1`, `2612.34111v1`, `2611.31101v1`, `2609.26625v1`, `2608.28179v1`, `2608.12222v1`, `2512.08203v1`, `2509.24373v1` (plus `2610.34697v1` verified in R1).

---

## 1. Full 12-Proposal Deduplication Matrix (vs Historical `R1-E` Catalog & Round 1)

| ID | Layer | Object & Imported Mechanism | Overlap w/ History (`R1-E`) or R1 | Decision | Blind ID |
|---|---|---|---|---|---|
| `R2-A Q1` | L2 | Video/action world-model **speculative execution trees** (wide-shallow vs narrow-deep compute graph under channel delay) | None in history/R1. Distinct from `2612.38546v1` (single-path camera warp) & `2612.34111v1` (edge-offloaded LLM token verify). FEC-immune! | **Shortlist** | `R2-Cand-4` |
| `R2-A Q2` | L1 | Shared-randomness exact speculative sampling governed by likelihood-ratio tails $p_{\mathrm{esc}} \ge \sup_S [P_x(S)-KQ(S)]_+$ | None in R1, **but heavy overlap** with Relative Entropy Coding / Minimal Random Coding / Poisson Functional Representation ($D_\infty$ tail bounds well known). | Drop (lit overlap) | — |
| `R2-A Q3` | L1+L2 | Equal-mean packet-loss correlation flips drafted candidate pair `{A,B}` vs `{C,C}` | Duplicates the core equal-mean correlated-erasure mechanism of `R2-C Q2` with smaller gap (`0.5475` vs `0.525`) and extra verification feedback. | Merge into `R2-C Q2` | — |
| `R2-B Q1` | L2 | Retrospective trajectory-revision message $\Delta(q)$ for private receiver tracking query (`DanceTrack`) | Novel vs `receiver_memory` (causal action filtering), but `DanceTrack` (~100 GB) exceeds proxy bandwidth and binary model admits trivial sufficient statistic (quantized diff + scalar $\alpha$). | Defer (data/model blocker) | — |
| `R2-B Q2` | L2 | **Missing Masker Problem**: losing audio packet $t-1$ removes auditory forward masking, reversing optimal equal-rate reconstruction of received packet $t$ | Zero overlap with R1, history, neural psychoacoustic codecs (`2101.00054v1`, `2505.07235v1`), or speech PLC (`2512.08203v1`). Brand-new audio modality (`FSDD`). | **Shortlist** | `R2-Cand-2` |
| `R2-B Q3` | L1 | Hyperarticulating neural speech codec (RSA competitor-targeted phonetic cue exaggeration) | Novel, but proposer explicitly notes small-vocab datasets (FSDD/SpeechCommands) are crushed by 4-bit protected transcript coding; requires open-vocab LibriSpeech + human listeners. | Defer (R3+ if open-vocab speech available) | — |
| `R2-C Q1` | L2 | **Counterfactual channel-replay conformal prediction** for simultaneous multi-field certification under error-dependence shift at matched field confidence | Zero overlap with R1/history. Distinct from online scalar-distortion CP w/ feedback (`2509.24373v1`) and post-hoc wireless CP (`2609.26625v1`). | **Shortlist** | `R2-Cand-6` |
| `R2-C Q2` | L1+L2 | **Set-valued semantic representation coding (`AAB` vs `MDS (ABC)`)** under equal-mean correlated erasures & receiver confusion geometry | Directly resolves R1-P4's MDS killer via a provable two-way regime reversal (`11%` vs `16.67%`; `25%` vs `29%`). Distinct from noiseless Witsenhausen (1976) & `AliasBit`. | **Shortlist** | `R2-Cand-1` |
| `R2-C Q3` | L2 | Anytime-valid paired e-processes for reversing channel-conditioned selective deferral | Novel vs R1, but requires ~400+ rounds of paired delayed expert audits after change and heavily competes with group-specific ACI / CUSUM. | Drop (high sample cost) | — |
| `R2-D Q1` | L1+L2 | **Capacity-matched Hard-Erasure vs Soft-Evidence phase transition** in generative factual-perceptual decoding (Blackwell experiment comparison) | **Sole allowed R1 continuation** (builds on R1-P1's equal-variance discovery; escalates from gain ratio to absolute optimal-frontier crossover in both $p^\star$ and $\delta^\star$). | **Shortlist** | `R2-Cand-3` |
| `R2-D Q2` | L1+L2 | **Streaming inner-product sketches** for verifying unseen receiver-generated semantic repairs & adaptive candidate-overfitting law ($\log K_{\max} \propto m_{\mathrm{rx}}\gamma^2$) | Distinct from R1 `Cand-1` (exact hash fails under small drift); imports AMS/CountSketch + adaptive data analysis (Dwork et al. 2015) into generative recovery. | **Shortlist** | `R2-Cand-5` |
| `R2-D Q3` | L1 | **Counterfactual coupling compression**: 1-bit rate separation between single-action realism and cross-intervention coupling | Completely novel pure-L1 mechanism from causal potential outcomes; zero overlap with R1 or history. | **Shortlist** | `R2-Cand-7` |

**Shortlist Balance:** 7 genuinely distinct candidates (`3 pure L2`, `3 L1+L2`, `1 pure L1`; only 1 direct R1 continuation `R2-D Q1`).

---

## 2. Detailed Literature Verification for All 7 Shortlisted Candidates

### 2.1 `R2-A Q1` (`R2-Cand-4`) — Speculative Execution Trees under Channel Delay
1. **Control Delayed, Not Denied: Low-Latency Video World Models with Speculative Camera Conditioning and Late-Arrival Correction** — arXiv:2612.38546v1 (2026-12-23, **preprint, full-text HTML verified**): https://arxiv.org/abs/2612.38546
   - *Overlap:* Explicitly hides input-waiting latency in video world models by starting denoising before actual edge control arrives, then revising latents on arrival.
   - *Substantive Difference:* Runs a **single predicted trajectory** using continuous camera-pose prediction + infinite-homography warping + DMD post-training. It does **not** allocate a branching speculative execution tree (wide-shallow vs narrow-deep) across discrete non-warpable actions as a function of the **channel delay distribution**.
   - *Strongest Comparable Baseline:* Single-path speculative prediction with late-arrival state revision (and action-independent precomputation).
2. **Hierarchical Adaptive Token Offloading (HATO) for Device-Edge Collaborative LLM Inference with Speculative Decoding** — Tang et al., arXiv:2612.34111v1 (2026-12-21, **preprint, full-text HTML verified**): https://arxiv.org/abs/2612.34111
   - *Overlap:* Device-edge speculative decoding under communication/compute competition.
   - *Substantive Difference:* Offloads device-drafted LLM tokens to an edge verifier; does not branch server-side sequential world-model execution across unknown delayed actions.
3. **OPT-Tree: Speculative Decoding with Adaptive Draft Tree Structure** — TACL 2025 (**published, OpenAlex metadata verified**, 115 cites): https://doi.org/10.1162/tacl_a_00735 ; also **JetSpec** (2026, preprint, abstract verified): https://arxiv.org/abs/2606.18394
   - *Overlap:* Optimizes adaptive speculative tree width/depth under a fixed token-budget constraint.
   - *Substantive Difference:* Optimizes tree topology solely against *token acceptance probabilities* with zero network delay distribution or post-arrival deadline residual compute.

### 2.2 `R2-B Q2` (`R2-Cand-2`) — The Missing Masker Problem (Auditory Forward Masking under Packet Loss)
1. **Glaris: Error-Resilient Semantic Communication for Speech Transmission over Packet-Loss Networks** — arXiv:2512.08203v1 (2025-12-09, **preprint, full-text HTML verified**): https://arxiv.org/abs/2512.08203
   - *Overlap:* Neural speech codec + generative latent priors + side-info PLC / in-band FEC under packet loss.
   - *Substantive Difference:* Focuses entirely on concealing *lost* packets and adding in-band FEC; never models how a lost preceding packet changes the auditory forward-masking threshold of the *next successfully delivered* packet.
2. **Psychoacoustic Calibration of Loss Functions for Efficient End-to-End Neural Audio Coding** — IEEE Signal Processing Letters 2020, arXiv:2101.00054v1 (**published, abstract verified**): https://arxiv.org/abs/2101.00054 ; and **MUFFIN: Multi-band Frequency Reconstruction for Neural Psychoacoustic Coding** — arXiv:2505.07235v1 (2025-05-12, **preprint, abstract verified**): https://arxiv.org/abs/2505.07235
   - *Overlap:* Psychoacoustic masking thresholds guiding neural audio codec distortion allocation.
   - *Substantive Difference:* Assumes lossless playback where the masking threshold is a deterministic function of the clean source waveform; ignores channel-erased maskers.
3. **Self-Supervised Test-Time Tuning for Packet Loss Concealment** — arXiv:2607.01823v1 (2026-07-02, **preprint, abstract verified**): https://arxiv.org/abs/2607.01823
   - *Strongest Comparable Baseline:* Equal-bit in-band FEC protecting the masker packet + modern PLC + standard history-independent neural codec quantization.

### 2.3 `R2-C Q1` (`R2-Cand-6`) — Counterfactual Channel-Replay Conformal Prediction
1. **Prediction-Powered Communication with Distortion Guarantees** — arXiv:2509.24373v1 (2025-09, **preprint, full-text HTML verified**): https://arxiv.org/abs/2509.24373
   - *Overlap:* Channel-adaptive conformal prediction for zero-delay semantic compression over erasure channels.
   - *Substantive Difference:* Uses *online* threshold updates with *per-step erasure feedback* ($E_t$ fed back at $t+1$) to guarantee long-run time-averaged scalar distortion. Does **not** study zero-feedback *counterfactual channel-trace replay* or simultaneous multi-field coverage under matched marginal confidence.
2. **Post-Hoc Conformal Prediction for Reliable Wireless Communications** — arXiv:2609.26625v1 (2026-09-22, **preprint, full-text HTML verified**): https://arxiv.org/abs/2609.26625 ; and **Calibrating Wireless AI via Meta-Learned Context-Dependent Conformal Prediction** — IEEE TSP 2026 (**published, OpenAlex metadata verified**, 17 cites): https://doi.org/10.1109/tsp.2026.3650912
   - *Overlap:* Wireless-channel-aware conformal uncertainty certification.
   - *Substantive Difference:* Evaluates single-target wireless outputs (beam ID, localization, interference) without separating multi-field *error dependence* from scalar confidence shift or replaying non-exchangeable deployment traces onto calibration sources.
3. **Conformal Prediction Beyond Exchangeability** — Barber et al., *Annals of Statistics* 2023 (**published, OpenAlex metadata verified**, 1486 cites): https://doi.org/10.1214/23-aos2276
   - *Overlap:* Finite-sample coverage under non-exchangeability via weighted quantiles.
   - *Substantive Difference:* Pays an explicit total-variation coverage-gap penalty under distribution shift; `R2-C Q1` exploits *replayability* of an exogenous channel trace $m_*$ on exchangeable source documents to obtain exact conditional validity without assuming channel exchangeability.
   - *Strongest Comparable Baseline:* Global/age-binned split conformal, temperature scaling, and learned joint-confidence calibration conditioned on scalar age/erasure rate.

### 2.4 `R2-C Q2` (`R2-Cand-1`) — Set-Valued Semantic Representation Coding (`AAB` vs `MDS (ABC)`)
1. **The Zero-Error Side Information Problem and Chromatic Numbers** — Witsenhausen, *IEEE Trans. Info. Theory* 1976 (**published, OpenAlex metadata verified**, 350 cites): https://doi.org/10.1109/tit.1976.1055607 ; and **Zero-Error Source-Channel Coding with Side Information** — *IEEE TIT* 2006 (**published, OpenAlex metadata verified**, 23 cites): https://doi.org/10.1109/tit.2006.881718
   - *Overlap:* Encoding semantic distinctions specifically against a receiver's confusion graph / side information.
   - *Substantive Difference:* Classical Witsenhausen/Körner theory assumes noiseless or fixed-graph zero-error channels, not **equal-mean correlated packet erasures** inducing a phase transition between non-MDS semantic duplication (`AAB`) and equal-bit `MDS (ABC)` under risk-controlled prediction-set cardinality.
2. **SayWhen: Set-Valued Semantic Commitment for Low-Regret Early Speech** — arXiv:2611.31101v1 (2026-11-23, **preprint, full-text HTML verified**): https://arxiv.org/abs/2611.31101
   - *Overlap:* Set-valued semantic decision making under partial/streaming uncertainty.
   - *Substantive Difference:* Test-time planner over LLM continuation hypotheses; no encoder codebook design and no erasure channel or MDS comparison.
3. **Strongest Comparable Baselines:** Equal-bit MDS erasure code (`ABC`), balanced repetition (`AAA`), unequal error protection (UEP), and unrestricted optimal joint source-channel codebook search (which can itself realize `AAB`).

### 2.5 `R2-D Q1` (`R2-Cand-3`) — Capacity-Matched Hard-Erasure vs Soft-Evidence Interface Phase Transition
1. **Rethinking Lossy Compression: The Rate-Distortion-Perception Tradeoff** — Blau & Michaeli, ICML 2019 (**published, OpenAlex metadata verified**, 610 cites): https://doi.org/10.48550/arxiv.1901.07821 ; and **On the Rate-Distortion-Perception Function** — Chen et al., *IEEE JSAIT* 2022 (**published, OpenAlex metadata verified**, 100 cites): https://doi.org/10.1109/jsait.2022.3231820
   - *Overlap:* Fundamental distortion-vs-perception tradeoff under TV/distribution constraints.
   - *Substantive Difference:* Assumes a noiseless bit-pipe of rate $R$, not a comparison of **capacity-matched (or $I(F;Z|C)$-matched) Blackwell-incomparable noisy vs erasure channel interfaces**.
2. **Lossy Compression, Realism, and Coordination** — arXiv:2608.12222v1 (2026-08-12, **preprint, full-text HTML verified**): https://arxiv.org/abs/2608.12222 ; and **Semantic Transferability of Generative Rate-Distortion-Perception Systems** — arXiv:2610.34697v1 (2026-10-26, **preprint, full-text HTML verified in R1**): https://arxiv.org/abs/2610.34697
   - *Overlap:* Common randomness and distribution-matching constraints in generative semantic compression.
   - *Substantive Difference:* Neither analyzes how posterior geometry across Hard-Erasure vs Soft-Evidence channel interfaces creates a dual crossover in factual prevalence $p^\star$ and perceptual tolerance $\delta^\star$.
3. **Classic Precedent:** Blackwell (1953), *Equivalent Comparisons of Experiments* (classical statistical decision theory; **classic precedent, full text not downloaded**).
   - *Strongest Comparable Baselines:* Matching conditional mutual information $I(F;Z|C)$ (not just capacity $C$), short-block FEC over the soft/erasure channels, and independently optimized constrained decoders under multi-attribute joint realism.

### 2.6 `R2-D Q2` (`R2-Cand-5`) — Streaming Inner-Product Sketches & Adaptive Generator Overfitting
1. **Preserving Statistical Validity in Adaptive Data Analysis** — Dwork et al., STOC/Science 2015 (**classic precedent, abstract/theorem known, full text not downloaded**); **AMS / CountSketch** — Alon-Matias-Szegedy (1999) & Charikar et al. (2002).
   - *Overlap:* Mathematical foundation of inner-product sketching and overfitting to finite measurements under adaptive selection of $K$ queries.
   - *Substantive Difference:* Never applied to generative semantic communication where a receiver's generative model synthesizes unseen local image/audio repairs after packet loss and overfits a rate-limited transmitted sketch.
2. **CCV: Compositional Consensus Verification for Multimodal Geometry Reasoning** — arXiv:2612.40941v1 (2026-12-24, **preprint, abstract verified**): https://arxiv.org/abs/2612.40941 ; **Loss-Resilient Semantic Communication over Packet-Loss Networks at Extreme-Low Bandwidth** — arXiv:2608.19590v1 (2026-08-20, **preprint, abstract verified**): https://arxiv.org/abs/2608.19590
   - *Strongest Comparable Baselines:* Equal-bit direct quantized feature/residual coding, equal-bit forward FEC/MDS on base features, random linear projection reconstruction (compressed sensing), and zero-bit learned receiver confidence estimator.

### 2.7 `R2-D Q3` (`R2-Cand-7`) — Counterfactual Coupling Compression
1. **Towards Causal Representation Learning** — Schölkopf et al., *Proc. IEEE* 2021 (**classic precedent, full text not downloaded**); **Semantic Transferability of Generative RDP Systems** — arXiv:2610.34697v1 (2026-10-26, **preprint, full-text HTML verified**): https://arxiv.org/abs/2610.34697
   - *Overlap:* What information a compressed representation preserves across downstream tasks or interventions.
   - *Substantive Difference:* `2610.34697v1` studies single-output transfer across tasks; `R2-D Q3` isolates **cross-intervention coupling** (where single-action marginal distributions and individual log-loss are identical, yet joint relational error separates completely).
   - *Strongest Comparable Baselines:* Equal-bit direct geometry/normal/attribute coding, standard VQ/VAE reconstruction bottleneck, and conditionally shuffled-nuisance training control.

---

## 3. Round 2 External Dataset Discovery & Acquisition Audit (Section 4)

Before matching local resources, we evaluated ideal non-image / cross-domain public sources for Round 2:

| Candidate Source | Official URL & License | Key Annotations & Independent Unit | Verdict in R2 |
|---|---|---|---|
| **FSDD (Free Spoken Digit Dataset)** | https://github.com/Jakobovski/free-spoken-digit-dataset (`CC-BY-SA-4.0`) | 3,000 real human spoken digit WAVs (8 kHz mono, 10 digits `0–9`), **6 distinct human speakers** (`george`, `jackson`, `lucas`, `nicolas`, `theo`, `yweweler`, 500 utterances each). | **ACQUIRED & VERIFIED** (~15 MB). Zero local history overlap; 3,000 unique WAV SHA-256 hashes. Partitioned strictly by speaker into `FSDD-DEV-4SPK` (4 speakers, 2,000 wavs, manifest `d20059ac5876b73c`) and **LOCKED** `FSDD-HOLD-2SPK` (`theo` + `yweweler`, 1,000 wavs, manifest `1aa4656c32796015`). Registered in `DATASETS.csv`. |
| **CORD-v2** (acquired in R1) | https://huggingface.co/datasets/naver-clova-ix/cord-v2 (`CC-BY-4.0`) | Multi-field receipt OCR/NER structure (`total`, `subtotal`, `tax`, `cash`, `change`, `menu`). Independent unit: receipt document. | Valid for multi-field structured certification (`R2-C Q1`) & factual-prevalence interface testing (`R2-D Q1`), with `CORD-V2-TEST100` still **100% locked untouched** for Phase-5 confirmation! |
| **FUNSD** (acquired in R1) | https://huggingface.co/datasets/nielsr/funsd (research non-commercial) | Scanned forms with RGB images, word OCR, bounding boxes, NER labels (`question`/`answer`/`header`). Independent unit: scanned form. | Valid for `R2-C Q1`, `R2-C Q2` (OCR/entity confusion sets), and `R2-D Q2` (feature sketches on real forms), with `FUNSD-TE50` still **100% locked untouched**! |
| **Google SpeechCommands v0.02** | https://huggingface.co/datasets/google/speech_commands (`CC-BY-4.0`) | 105k utterances, 35 words, speaker IDs. | Rejected for R2 rapid probe due to 112 MB archive timing out at ~70 KB/s proxy speed; replaced cleanly by compact `FSDD` (3,000 real spoken wavs, 6 speakers). |
| **DanceTrack** | https://github.com/DanceTrack/DanceTrack | Multi-object crossing videos w/ track IDs. | Deferred (>100 GB; infeasible over current proxy; noted as blocker for `R2-B Q1`). |
| **MIT Multi-Illumination** | https://projects.csail.mit.edu/illumination/ | 1,015 scenes × 25 controlled lighting directions. | Deferred for R2 (>10 GB raw download); if `R2-D Q3` survives blind review, would require small subset fetch or deferring to R3. |

**What `FSDD` can and cannot prove:**
- **Can prove:** Real human speech spectro-temporal forward-masking energy dynamics (`R2-B Q2`), real degraded-acoustic-receiver confusion geometries across 10 spoken digits (`R2-C Q2`), and multi-digit spoken command structured certification (`R2-C Q1`) with true **speaker-disjoint** confirmation (`theo`, `yweweler`).
- **Cannot prove:** Open-vocabulary conversational speech intelligibility or human subjective MOS (requires human listening + LibriSpeech, which must be flagged explicitly as a scope boundary).

---

## 4. Private Blind-Review Mapping (Withheld from `R2_candidates_blind.md`)

| Blind ID | Source Proposal | Layer | R1 Continuation? |
|---|---|---|---|
| `R2-Cand-1` | `R2-C Q2` (Set-Valued `AAB` vs `MDS (ABC)`) | L1 + L2 | No |
| `R2-Cand-2` | `R2-B Q2` (Missing Masker Problem, Audio) | L2 | No |
| `R2-Cand-3` | `R2-D Q1` (Hard-vs-Soft Posterior Interface Phase Transition) | L1 + L2 | **Yes (R1-P1)** |
| `R2-Cand-4` | `R2-A Q1` (Speculative Execution Trees under Channel Delay) | L2 | No |
| `R2-Cand-5` | `R2-D Q2` (Streaming Inner-Product Sketches & Adaptive Overfitting) | L1 + L2 | No |
| `R2-Cand-6` | `R2-C Q1` (Counterfactual Channel-Replay Conformal Prediction) | L2 | No |
| `R2-Cand-7` | `R2-D Q3` (Counterfactual Coupling Compression) | L1 | No |
