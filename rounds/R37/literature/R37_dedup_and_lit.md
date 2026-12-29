# Round 37 Deduplication, Historical Overlap & Prior-Art Verification (`R37-DEDUP`)

- **Cycle / Round**: Cycle 10 · Round 1 (`R37` — Fresh-Object Broad Exploration)
- **Date**: 2026-12-29
- **Inputs**: Four cleanroom independent ideation dossiers (`R37_A.md`, `R37_B.md`, `R37_C.md`, `R37_D.md`, 12 total proposals, all produced with `agy-codex --effort xhigh` in isolated cleanrooms with zero access to R1–R36 conclusions or local datasets).
- **Zero-Download Compliance**: Zero raw experimental datasets downloaded during `R37-DEDUP`; only official public metadata/headers/S3 directory listings and arXiv search/HTML pages were inspected.

---

## 1. Deduplication Against Complete R1–R36 History (`12 -> 7` Blind Review Candidates)

| Proposal | Layer | Object / Target Dataset | Historical Overlap Audit (R1–R36) | Decision | Blind ID |
|---|---|---|---|---|---|
| `R37-A1` | L1 | Synchronized wearable phase (`UCI HARTH`) | Textbook Slepian–Wolf / Wyner–Ziv correlated side-information XOR ($M=P$, $Q=L\oplus P \implies M\oplus Q=L$); classical 1973–1976 distributed source coding. | **Archive (Classical Textbook)** | — |
| `R37-A2` | L1 | Mate-in-1 early commitment (`Lichess Puzzles`) | Equivalent to semantic-equivalence-class / list-acceptable-answer compression (closely related to R9-P1/R12-C1 BFCL executable equivalence); curated chess puzzles also have near-unique solutions ($q$ likely tiny). | **Archive (Overlap + High Collapse Risk)** | — |
| `R37-A3` | L1 | Concentrating identity errors for complete bibliographies (`AllenAI S2AND`) | **Fresh object & mechanism** vs R1–R36 (distinct from R33-Blind-2 MAP correlation clustering: sender holds resolved partition and quantizes it under exact-cluster lookup utility vs pairwise Rand fidelity). | **Shortlist** | **`Blind-5`** |
| `R37-B1` | L1 | Continuation entropy rewriting past (`Lichess Games`) | Artifact of power-sharpening unmarginalized sequence probabilities ($\beta>1.5$); ordinary posterior marginalization ($\beta=1$) eliminates the reversal cleanly (`80.0%`). | **Archive (Trivial Baseline Collapse)** | — |
| `R37-B2` | L1 | Selection-induced odds-ratio reversal under marginal calibration (`UCI 321`) | **Fresh object & mechanism** vs R1–R36 (`UCI 321` Portuguese meters never touched; distinct from R36-C2 Belgian Fluvius range-max queries). | **Shortlist** | **`Blind-3`** |
| `R37-B3` | L1 | First-packet latent hypothesis persistence in warm-started diffusion (`Argoverse 2`) | **Partial adjacency flagged** vs `R9-P2` (continuous probability-flow ODE arrival-order amplification) and `R11-Blind-6` (score-corrector relational window). Distinct mechanism (partial re-noise warm start $x_K=q+\rho^K(x_0-q)$ with exact denoiser on trajectories), kept as high-risk Layer-1 probe for blind attack. | **Shortlist (Adjacency Flagged)** | **`Blind-7`** |
| `R37-C1` | L2 | Predictive tracking matching error time-profile to equal-delivery gap distribution (`Argoverse 2`) | **Fresh object & decision variable** vs R1–R36 (unlike R34-Blind-1 / R35-Blind-4 single-slot commit-vs-wait stopping, embeds 3-action cyclic additive-impossibility certificate over 32 tracks, survives 1-slot buffer & delay, includes linear-coding bound). | **Shortlist** | **`Blind-1`** |
| `R37-C2` | L2 | Overlapping vs complementary visual evidence (`GQA`) | **Substantial overlap** with our R22–R32 multi-view complementarity–redundancy program (`Law 22/24A` on COIL-100/ALOI) and classical Multiple-Description Coding; `GQA` also shares COCO/Flickr source images already heavily explored in R1–R25. | **Archive (Historical Overlap + Source Reuse)** | — |
| `R37-C3` | L2 | Serial delay correlation flipping parallel vs contingent multi-hop retrieval graph (`HotpotQA FullWiki`) | **Fresh mechanism** vs R15-Blind-2 (which varied *erasure* correlation at 50% delivery). Here delivery is `100%`, mean delay is `10`, and marginal latency histograms are identical; serial correlation $q$ flips the reasoning graph topology itself (parallel vs contingent chain) and survives 1-tick hold. | **Shortlist** | **`Blind-2`** |
| `R37-D1` | L1 | Composable rainflow fatigue residue quantization (`Vänersborg Bridge SHM`) | **Brand-new domain & mechanism** (civil structural fatigue mechanics, non-commutative 4-point stack-order continuation distortion). | **Shortlist** | **`Blind-4`** |
| `R37-D2` | L2 | Interactive 3+2+1 pooled testing of speech ambiguity (`UCI 195`) | High collapse risk from sparse top-2 ambiguity ($K\le 1$ solved exactly by 6-bit one-way sparse mask) and multi-turn framing overhead; weaker than `D1` and `D3`. | **Archive (High Sparsity/Framing Collapse)** | — |
| `R37-D3` | L2/L1 | Compressing counterfactual off-policy losses in optimal stopping (`UCI 321`) | **Fresh mechanism** vs R14/R18/R22/R30/R34 (which varied receiver stopping under channel delay distributions); here sender provisions finite-rate stopping policies and off-policy unreachable-node regret separates clients with identical optimal policy/values. | **Shortlist** | **`Blind-6`** |

**Portfolio Balance**: **4 Layer-1** (`Blind-3`, `Blind-4`, `Blind-5`, `Blind-7`) + **2 Layer-2** (`Blind-1`, `Blind-2`) + **1 Layer-1/L2 Bridge** (`Blind-6`) across **5 completely untouched public datasets** (`Argoverse 2`, `HotpotQA FullWiki`, `UCI 321 Electricity`, `Vänersborg Bridge SHM`, `AllenAI S2AND`). Zero reuse of COCO, ImageNet, Kodak, CLINC150, LibriSpeech, or Fluvius.

---

## 2. Verified Prior Art & Substantive Differences (`Blind-1 .. Blind-7`)

All 2026 arXiv papers below were queried via the rate-limited arXiv API (`literature-search-arxiv`), and the closest conceptual overlaps (`2612.27765v1`, `2611.01724v2`, `2610.41145v1`) were verified from full-text HTML.

### `Blind-1` (Predictive Tracking Under Equal-Delivery Gap Distributions — `Argoverse 2`)
- **Closest Recent Work**:
  1. H. Trinh, *"Prediction-Induced Sparsity for Tracked FMCW Radar: A Track-Conditioned Event-Gap FPGA Architecture"*, [arXiv:2610.41145v1](https://arxiv.org/abs/2610.41145v1) (`Preprint, Oct 2026`; **Full HTML verified**). Uses tracker prior mean and covariance to shrink event-gap resonator support on FPGA.
  2. *"Conformal Packet Delay Budget Estimation for TSN-5G Networks"*, [arXiv:2612.37468v1](https://arxiv.org/abs/2612.37468v1) (`Preprint, Dec 2026`; **Abstract verified**). Online conformal quantile estimation of packet delay budget.
- **Classic Precedents**:
  1. Y. Sun, Y. Polyanskiy, E. Uysal, *"Sampling of the Wiener Process for Remote Estimation over a Channel with Random Delay"*, IEEE Trans. Information Theory, 2020 (**Published, classic precedent**).
  2. A. Maatouk et al., *"The Age of Incorrect Information: A New Performance Metric for Status Updates"*, IEEE/ACM Trans. Networking, 2020 (**Published, classic precedent**).
  3. I. Kadota et al. (IEEE/ACM ToN 2018) & V. Tripathi / E. Modiano (MobiHoc 2019), Whittle-index multi-source AoI/MSE scheduling over unreliable/Markovian channels (**Published, classic precedent**).
- **Overlap & Substantive Difference**: Classic remote-estimation and Whittle-index literature studies scheduling over i.i.d. or Markovian bursty channels, typically with homogeneous or monotonically growing estimation error (e.g., Wiener/OU processes). `Blind-1` isolates **equal packet delivery (`20%`) AND equal mean gap (`5`)** across 136 exact gap survival laws and pits *transient* vs *persistent* object-specific error decay profiles $r_i(k)$ against $F_L(H)=\mathbb E_H[\min(G,L)]$.
- **Strongest Comparable Baseline & Vulnerability**: An explicit analytical Whittle/marginal-value index $\hat V_i(H)=\sum_{k}\hat r_i(k)\Pr_H(G>k)$ using Kalman covariance growth (which could reduce the AI claim to a closed-form scheduling rule), plus equal-bit learned nonlinear trajectory coding.

### `Blind-2` (Serial Delay Correlation Flipping Multi-Hop Retrieval Graph — `HotpotQA FullWiki`)
- **Closest Recent Work**:
  1. *"Look Closer, Look Back, or Wait for Agentic Streaming Video Understanding"*, [arXiv:2611.24267v2](https://arxiv.org/abs/2611.24267v2) (`Preprint, Nov 2026`; **Abstract verified**). Adaptive retrieve-vs-wait decisions under streaming latency limits.
  2. *"DynaFlow: Learning Free-Form Multi-Agent Orchestration"*, [arXiv:2610.34467v2](https://arxiv.org/abs/2610.34467v2) (`Preprint, Oct 2026`; **Abstract verified**). Dynamic workflow synthesis for multi-agent tool execution.
  3. Huang et al., *"Rank-Preserving Pruning and the Limits of Aggregate SLOs in Deadline-Constrained Multi-Evidence Retrieval"*, [arXiv:2612.36494](https://arxiv.org/abs/2612.36494) (`Preprint, Dec 2026`; **Full HTML verified in R15**). Shows aggregate latency SLOs hide multi-evidence completion failures.
- **Classic Precedent**: J. Dean & L. A. Barroso, *"The Tail at Scale"*, CACM 2013 (**Published, classic precedent**). Introduced hedged requests and noted that correlated backend slowness defeats independent hedging.
- **Overlap & Substantive Difference**: Prior RAG orchestration and hedged-request papers optimize mean/tail latency or erasure reliability. `Blind-2` locks delivery at `100%`, mean delay at `10`, AND identical per-request delay histograms ($P(D=4)=P(D=16)=1/2$), varying ONLY **serial correlation $q$ between consecutive request delays** to flip the optimal reasoning graph from parallel independent fan-out to contingent evidence-driven chaining.
- **Strongest Comparable Baseline & Vulnerability**: Fixed-timeout hedging (launch backup at $t=4$), speculative prefetching of likely 2nd-hop entities, and equal-bit server-side bundled retrieval.

### `Blind-3` (Selection-Induced Odds-Ratio Reversal Under Marginal Calibration — `UCI 321`)
- **Closest Recent Work**:
  1. J. Fan, J. Park, T. P. T. Vo, N. J.-B. Brunel, *"Beyond Imputation: Mask-Adaptive Conformal Prediction via Tree Embeddings on General Missing Data Mechanisms"*, [arXiv:2611.01724v2](https://arxiv.org/abs/2611.01724v2) (`Preprint, Dec 2026`; **Full HTML verified**). Establishes mask-conditional conformal coverage under MCAR/MAR/MNAR without imputation.
  2. *"PRISM: Rethinking the Imputation Pipeline for Irregular Multivariate Time Series Forecasting"*, [arXiv:2612.07577v2](https://arxiv.org/abs/2612.07577v2) (`Preprint, Dec 2026`; **Abstract verified**). Critiques MCAR masking heuristics for multivariate time-series imputation.
  3. *"Identification and Estimation of Causal Estimands with Missing Not at Random Data"*, [arXiv:2609.20113v1](https://arxiv.org/abs/2609.20113v1) (`Preprint, Sep 2026`; **Abstract verified**).
- **Classic Precedents**: J. Berkson (1946) collider/selection paradox; D. B. Rubin (Biometrika 1976) MNAR missing-data mechanisms; M. Zaffran et al. (ICML 2023/2024) missing-data conformal prediction; Sinkhorn / Iterative Proportional Fitting (IPF) invariance of odds ratios under unary scaling (**Published, classic precedents**).
- **Overlap & Substantive Difference**: `2611.01724v2` and Zaffran et al. guarantee *marginal/mask-conditional* validity of a single target $Y$. `Blind-3` studies **joint pairwise dependence** between two *co-omitted* variables under a known fixed-budget competitive selector $P(M\mid X,Y)=w(z)/(w(z)+w(x)+w(y))$, where log-convexity of $1/(c+d(X+Y))$ yields exact $\Delta\log\operatorname{OR}=\log\frac{(c+d)^2}{c(c+2d)}>0$ that survives arbitrary unary marginal recalibration $P_0(x,y)a(x)b(y)$.
- **Strongest Comparable Baseline & Vulnerability**: (i) Direct 153-bit ternary categorical encoding of all 96 readings + 103-bit refinement (`256` bits total) may completely eliminate the motivation for competitive sub-sampling; (ii) mathematically, this is direct Bayesian conditioning on a known collider mechanism (Berkson's paradox / MNAR Bayes rule), so novelty hinges on whether real adaptive encoders trigger strong, practically consequential joint-event sign reversals.

### `Blind-4` (Composable Rainflow Fatigue Residue Quantization — `Vänersborg Bridge SHM`)
- **Closest Recent Work — CRITICAL CONCEPTUAL PRECEDENT**:
  1. J. He & D. Yu, *"Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression"*, [arXiv:2612.27765v1](https://arxiv.org/abs/2612.27765v1) (`Preprint, 17 Dec 2026`; **Full HTML verified**). Proves that *"static fidelity does not imply continuation fidelity"*: two compressed KV caches with zero static output error conceal differing softmax partition masses $D_S(q)$ that diverge upon appending a suffix $X$, motivating continuation-aware compositional quantization.
- **Classic Precedents**: ASTM E1049-85 four-point rainflow counting; C. Amzallag et al. (Int. J. Fatigue 1994); Bureau Veritas NI 611 §4.3 (2020) and Marsh et al. / Nieslony reviews of uncompressed rainflow residue concatenation (**Published engineering standards**).
- **Overlap & Substantive Difference**: `2612.27765v1` explicitly established the overarching principle of *append-observational / continuation-aware compression* for **commutative associative monoid sums** $(N_S, D_S)$ under softmax normalization. `Blind-4` instantiates continuation-aware compression in a **non-commutative, order-dependent 4-point stack-reduction operator**: even when local damage, endpoints, extrema, boundary directions, AND the sorted multiset of residual ranges are all identical (zero static AND zero commutative-multiset error), permuting residual *ordering* creates a `1,296×` MSE separation at 1 bit.
- **Strongest Comparable Baseline & Vulnerability**: Quantized top-$k$ ordered reversals with classical residue concatenation, end-to-end 2-encoder VQ trained directly on joined damage, and the real-data headroom risk that $H_{\rm boundary}$ on 1,024-sample Vänersborg Bridge strain blocks is negligible (`< 1%`) or single-bridge idiosyncratic.

### `Blind-5` (Concentrating Identity Errors to Preserve Complete Bibliographies — `AllenAI S2AND`)
- **Closest Recent Work**:
  1. S. Subramanian, D. King, D. Downey, S. Feldman, *"S2AND: A Benchmark and Evaluation System for Author Name Disambiguation"*, [arXiv:2103.07534](https://arxiv.org/abs/2103.07534) (`Published, JCDL 2021`; benchmark documentation verified).
  2. *"From Search Knobs to Workload Depth: Workload-Calibrated ANNS Evaluation for Cross-Modal Retrieval"*, [arXiv:2612.30078v1](https://arxiv.org/abs/2612.30078v1) (`Preprint, Dec 2026`; **Abstract verified**). Adjacent theme of metric mismatch between proxy retrieval fidelity and downstream completeness.
- **Classic Precedents**: Coreference/clustering completeness vs pairwise Rand metrics (Vilain et al. MUC; Bagga & Baldwin B-Cubed; Luo CEAF); task-oriented / Bayes-risk vector quantization (Lloyd–Max with arbitrary non-additive distortion $d(\pi,\hat\pi)$) (**Published, classic precedents**).
- **Overlap & Substantive Difference**: The mismatch between pairwise Rand/F1 and exact-cluster match is well known in clustering evaluation; `Blind-5` maps it to finite-rate lossy partition coding (8 bits over $2{,}627{,}625$ balanced 16-record partitions) with a matched-confusion-matrix star-vs-triangle witness (`0%` vs `25%`).
- **Strongest Comparable Baseline & Vulnerability**: (i) Changing the encoder argmax from pairwise Hamming distance to exact-cluster match inside a fixed 256-codeword VQ is standard Bayes-risk quantization; (ii) on unequal-size real S2AND blocks, directly encoding the 1–2 largest clusters verbatim (leaving the rest as singletons) may dominate any fixed partition codebook.

### `Blind-6` (Compressing Counterfactual Off-Policy Losses in Optimal Stopping — `UCI 321`)
- **Closest Recent Work**: ArXiv query for `"optimal stopping" + "policy compression"` returned `0` direct hits (`q6_stopping_compress.json`).
- **Classic Precedents**:
  1. A. N. Elmachtoub & P. Grigas, *"Smart 'Predict, then Optimize'"* (SPO), Management Science, 2022 (**Published, classic precedent**).
  2. D. F. Ciocan & V. V. Mišić, *"Interpretable Optimal Stopping"*, Management Science, 2022 / INSEAD WP 2020/01 (**Published, classic precedent**).
  3. Decision-focused learning / task-based quantization (Shlezinger et al., IEEE TSP 2020) and rate-distortion policy compression (Tishby & Polani 2011) (**Published, classic precedents**).
- **Overlap & Substantive Difference**: SPO and decision-focused learning optimize predictors for downstream *on-policy* decision quality. `Blind-6` demonstrates a clean finite-rate communication converse: even if the encoder already knows the *exact* optimal stopping policy $\pi_i^*$, optimal value $V_i(\pi_i^*)$, and every on-policy reward, compressing across heterogeneous sources to $2^B$ shared policies requires retaining **counterfactual regret at unreachable decision nodes** (`0.75` vs `1.25`, `-40%` across all 10 1-bit dictionaries).
- **Strongest Comparable Baseline & Vulnerability**: Direct $k$-medoids / facility-location clustering on the full empirical regret matrix $L_i(\pi)$ trivially discovers the optimal dictionary once $L_i(\pi)$ is computed, raising the sharp question of whether `Blind-6` is a genuinely new communication principle or a tautological observation about clustering loss matrices rather than optimal actions, plus whether real `UCI 321` clients have non-trivial out-of-sample $H_{\rm off}(B) \ge 0.5\%$.

### `Blind-7` (First-Packet Latent Hypothesis Persistence in Warm-Started Progressive Diffusion — `Argoverse 2`)
- **Closest Recent Work**:
  1. *"TRACER: Temporal Response-Aware Calibration for Error Reduction in Quantized Causal World Models"*, [arXiv:2612.35525v1](https://arxiv.org/abs/2612.35525v1) (`Preprint, Dec 2026`; **Abstract verified**). Studies temporal error compounding in causal DiT world models.
  2. *"EcoVideo++: Characterizing and Exploiting Tri-dimensional Capability Boundaries for Collaborative Video Diffusion"*, [arXiv:2612.41193v1](https://arxiv.org/abs/2612.41193v1) (`Preprint, Dec 2026`; **Abstract verified**).
- **Classic Precedents**: C. Meng et al., *"SDEdit"* (ICLR 2022); A. Lugmayr et al., *"RePaint"* (CVPR 2022); L. Wu et al., *"Practical and Asymptotically Exact Conditional Sampling in Diffusion Models"* (Twisted Diffusion Sampler / SMC, NeurIPS 2023); classical Markov-chain geometric mixing rate $x_K = q + \rho^K(x_0 - q)$ (**Published, classic precedents**).
- **Historical Adjacency**: Adjacent to our own `R9-P2` (diffusion probability-flow ODE arrival-order effect) and `R11-Blind-6` (exact-score diffusion relational window).
- **Strongest Comparable Baseline & Vulnerability**: Cold-start conditional diffusion (`eps=0.5`, $\rho=0$) using the exact same total NFE budget on the buffered 384-bit (48-byte!) packet pair immediately eliminates all order dependence; the analytical witness is mathematically identical to insufficient burn-in of a slow-mixing 2-state Gibbs/re-noise chain (`eps=0.05, K=2`).

---

## 3. Public Dataset Availability & Metadata Audit (Zero Raw Bytes Downloaded)

| Dataset (Candidate) | Official Source & Verified Status | License | Independent Unit | Footprint & Practical Access Notes |
|---|---|---|---|---|
| **Argoverse 2 Motion Forecasting** (`Blind-1`, `Blind-7`) | `https://argoverse.github.io/user-guide/tasks/motion_forecasting.html` (`HTTP 200`); public S3 bucket `https://s3.amazonaws.com/argoverse/?list-type=2&prefix=datasets/av2/motion-forecasting/` (**verified live XML listing**) | **CC BY-NC-SA 4.0** (noncommercial) | Complete 11s driving scenario | Individual scenario `.parquet` files are `55–160 KB` each and directly fetchable via HTTPS (`200` scenarios $\approx 25\text{ MB}$), avoiding the bulk archive! Zero prior use in R1–R36. |
| **HotpotQA FullWiki** (`Blind-2`) | `https://huggingface.co/datasets/hotpotqa/hotpot_qa` (**HF API `200 OK`**; original CMU site `502`) | **CC BY-SA 4.0** | Question + shared supporting-doc pair cluster | Scouted in R15 (`HOTPOTQA-HF-SCOUT`, `0` downloads, `0` opens). Note: `fullwiki` requires external Wikipedia intro corpus (`~1.6 GB` bz2) or a clearly separated distractor/subgraph pool; document corpus scope strictly if selected. |
| **UCI ElectricityLoadDiagrams20112014 (`UCI 321`)** (`Blind-3`, `Blind-6`) | `https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip` (**`HTTP 200 OK`**) | **CC BY 4.0** | Individual client (`370` Portuguese clients) | `~261 MB` zip (`140,256` quarter-hour ticks/client). Completely distinct from R36-C2 Belgian Fluvius meters; zero prior use in R1–R36. |
| **Vänersborg Bridge SHM (`Zenodo 8300495`)** (`Blind-4`) | `https://zenodo.org/records/8300495` (**API `200 OK`**, `DiB.zip` `551.75 MB`) | **CC BY 4.0** | Complete bridge-opening event (`64` openings) | `551.75 MB` zip; single bridge structure (cross-structure generalization explicitly out of scope). Zero prior use in R1–R36. |
| **AllenAI S2AND (`aminer` / `kisti`)** (`Blind-5`) | `https://ai2-s2-research-public.s3.amazonaws.com/?list-type=2&prefix=s2and-release-arrow/` (**verified live S3 listing**; old `s2and_mini.tar.gz` URL is `404`) | **ODC-BY** (dataset; some MAG affiliations) | Ambiguous-name block (grouped by overlapping authors/records) | Full Arrow release is `~10.1 GiB`, **BUT** individual `aminer/aminer_clusters.json` (`8.29 MB`), `papers.arrow` (`30.2 MB`), `signatures.arrow` (`21.7 MB`) are directly fetchable over plain HTTPS! Zero prior use in R1–R36. |

---

## 4. Handoff to Independent Blind Adversarial Reviewer (`R37-REV`)

All 7 candidates (`Blind-1 .. Blind-7`) are stripped of proposer identities (`A/B/C/D`), original filenames, and proposer priority rankings, and handed to an independent `--read-only --ephemeral --effort xhigh` Codex reviewer (`R37-REV`) for hostile mathematical verification, baseline/collapse auditing, and strict `>= 28/40` gating (with `0/7` explicitly authorized).
