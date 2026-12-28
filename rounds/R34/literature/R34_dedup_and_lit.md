# Round 34 Deduplication, Literature Verification & Public Dataset Audit (`R34-DEDUP`)

- **Cycle / Round**: Cycle 9 · Round 34 (Cross-Disciplinary Mechanism Transfer with R33 Anti-Collapse Guardrails)
- **Inputs**: 12 independent cleanroom `--effort xhigh` proposals from [R34_A.md](../proposals/R34_A.md), [R34_B.md](../proposals/R34_B.md), [R34_C.md](../proposals/R34_C.md), [R34_D.md](../proposals/R34_D.md)
- **Literature Search Scope**: Executed via `literature-search-arxiv` rate-limited scripts (6 arXiv API queries through `2026-12-29`, 4 closest recent arXiv papers verified from **full HTML text**, plus Zenodo/GitHub/UCI/NOAA/PhysioNet zero-download HTTP `HEAD` & API metadata probes).

---

## 1. Historical Deduplication Matrix (12 Proposals vs R1–R33 Archive -> 7 Blind Candidates)

| Raw ID | Layer & Source Discipline | Object & Decision Variable | Historical Overlap Check (R1–R33) | Disposition & Blind ID |
|---|---|---|---|---|
| `R34-C2` | L2 · Optimal stopping & sequential experimental design | `UCI HAR` sensor stream; commit vs wait under equal-mean latency (`{1,3}` vs `{2}`) with 2×2 non-separable Source × Channel expiry crossover | **100% Novel** (explicitly defeats `R33-Blind-1` channel-lookup collapse via 2×2 additive impossibility!) | **SELECT -> `Blind-1`** |
| `R34-D1` | L1 · Hydrological depression hierarchies (Fill–Spill–Merge) | `NOAA ETOPO 2022` DEM; minimax ultrametric merge tree + conditional subsurface flood storage curves under unknown inlets | **100% Novel** modality & mechanism across all 33 rounds | **SELECT -> `Blind-2`** |
| `R34-A3` | L1 · Graph 2-hop covers in max-plus algebra | `WfCommons Pegasus v1.4` (`10.66 MB`); reusable intermediate hub labels compressing $m\times n$ critical-path timing queries | **100% Novel** across all 33 rounds; zero-install pure CPU | **SELECT -> `Blind-3`** |
| `R34-C1` | L2 · Bayesian information design | `UCI Optdigits`; specialize (`U_1`) vs majority pooling under equal-marginal correlated backup cache (`00/11` vs `01/10`) with exact 2×2 non-separability | **100% Novel** Layer-2 mechanism (strictly beats Source-Only, Channel-Only, and ANY Additive policy!) | **SELECT -> `Blind-4`** |
| `R34-D2` | L1 · Shapley–Shubik assignment game & combinatorial auctions | `MassBank Europe 2026.03` (`239.6 MB`); submodular 3-way substitution-aware spectral peak coding for modified cosine matching | **100% Novel** modality & mechanism across all 33 rounds | **SELECT -> `Blind-5`** |
| `R34-B2` | L1 · Control reach-avoid viability & winning strategies | `DeepMind Boxoban`; nonanticipative winning-set decoding $\exists \pi \forall w$ vs MAP/Bayes expected cost under delayed refinement bits | **100% Novel** generative-receiver safety mechanism across all 33 rounds | **SELECT -> `Blind-6`** |
| `R34-D3` | L1 · Clinical decision curves + weighted interval scheduling | `MIT-BIH Arrhythmia` (`77.03 MB`); displacement-threshold probability coding $\tau_i = t + W(A\setminus\{i\}) - W(A\setminus N[i])$ for non-nested optimal review schedules | **100% Novel** across all 33 rounds; zero-install pure CPU | **SELECT -> `Blind-7`** |
| `R34-A1` | L1 · Assumption-based UNSAT cores | Linux/BusyBox Kconfig DIMACS (`Zenodo 19259177`) | Novel, **DEFERRED** on immediate tractability: Zenodo archive is single `5.11 GB` ZIP and `pysat`/`z3` not installed locally | **DEFER (Heavy archive/deps)** |
| `R34-A2` | L1 · Ternary abstract interpretation | `EPFL` combinational Boolean graphs | Close structural cousin to `R1-P4` CoSurvival & `R30-P1` pairwise erasure packing (both beaten by equal-bit MDS/XOR) | **EXCLUDE (Structural cousin)** |
| `R34-B1` | L1 · Counterfactual fixed-tape generative coupling | `AudioMNIST` acoustic tokens | Novel, but faces high arbitrary-sampler-coupling fragility (`R34-B` flags equivalent samplers may reverse effect) | **DEFER (Sampler fragility)** |
| `R34-B3` | L1 · Learn-then-Test worst-group release | `CLEVR` 3-fact color reports | Echoes `R22` 3rd-order parity perturbation; directly exposed to discriminative group-risk killer | **EXCLUDE (Deprioritized)** |
| `R34-C3` | L2 · Two-stage inventory control | `Fashion-MNIST` 8-job specialist batches | Proposer itself proves centralized XOR (`0.400`) & flexible interleaving (`0.475`) crush fixed-device joint scheduler (`0.4875`) | **EXCLUDE (Self-defeated by XOR)** |

---

## 2. Near-2-Year & Classic Literature Verification (Status Explicitly Tagged)

### `Blind-1` (`R34-C2`: Equal-Mean Latency Variance Optimal Stopping with Expiring Information Value)
- **Full-Text Verified Accepted Paper**: **Guan et al. (Embedded AI & Sensing Systems 2027, Nov 6, 2026)**, *"UniExit: A Unified Latency-Aware Early-Exit Runtime for Heterogeneous Edge AI"*, [arXiv:2611.09159v1](https://arxiv.org/html/2611.09159v1) (`FULL HTML VERIFIED`).
  - **Overlap / Difference**: Adapts local CNN/Transformer exit depth to predicted *mean/trend* runtime latency; does NOT hold mean latency strictly equal across regimes (`{1,3}` vs `{2}`) or prove a 2×2 non-separable Source × Channel stopping reversal via class-dependent expiration deadlines!
- **Abstract Verified Preprints**: **TrimMoE** ([arXiv:2608.00573v2](https://arxiv.org/abs/2608.00573v2), Aug 2026) & **EdgeServing** ([arXiv:2605.05527v1](https://arxiv.org/abs/2605.05527v1), May 2026). Neither studies equal-mean latency-variance reversals.
- **Strongest Baselines**: Unrestricted source-only stopping DP, channel-only initial decision with optimal continuation, best additive initial score, entropy/expected-delay heuristics, unrestricted 1-bit remote expert.

### `Blind-2` (`R34-D1`: Hydrological Depression Hierarchies & Subsurface Flood Storage Compression)
- **Full-Text Verified Preprint**: **Luo et al. (Dec 17, 2026)**, *"What Does Topography Tell a Flood Map Downscaling Model? An Empirical Study of Topographic Guidance"*, [arXiv:2612.27768v1](https://arxiv.org/html/2612.27768v1) (`FULL HTML VERIFIED`).
  - **Overlap / Difference**: Downscales coarse hydrodynamic flood maps using DEM features (`TG-PFT`), NOT bit-budgeted communication of unknown-inlet connected inundation volumes or minimax ultrametric merge trees with subsurface storage curves.
- **Published Classic Precedent**: **Barnes, Callaghan & Wickert (Earth Surface Dynamics, 2021)**, *Computing water flow through complex landscapes — Part 3: Fill–Spill–Merge* ([esurf-9-105-2021](https://esurf.copernicus.org/articles/9/105/2021/esurf-9-105-2021.html)).
- **Strongest Baselines**: GeoTIFF-Zstd / LERC / JPEG2000 followed by exact flood-fill, single-linkage merge tree + directly fitted component volume curves, spline-compressed volume curves.

### `Blind-3` (`R34-A3`: Max-Plus Two-Hop Critical-Path Labeling for Workflow Timing Queries)
- **Full-Text Verified Preprint**: **Kopelowitz, Korin & Roditty (Nov 2, 2026)**, *"Hardness Results for Approximate Distance Labeling in Sparse Graphs"*, [arXiv:2611.02821v1](https://arxiv.org/html/2611.02821v1) (`FULL HTML VERIFIED`).
  - **Overlap / Difference**: Establishes theoretical lower bounds for approximate *shortest-path* distance labeling in sparse unweighted graphs; does NOT study lossy bit-budgeted *max-plus longest-path* critical-path communication on real measured workflow DAGs (`WfCommons`).
- **Published Classic Precedent**: **Cohen, Halperin, Kaplan & Zwick (SIAM J. Comput., 2003)**, *Reachability and Distance Queries via 2-Hop Labels* ([10.1137/S0097539702403098](https://epubs.siam.org/doi/10.1137/S0097539702403098)).
- **Strongest Baselines**: Compressed raw task-duration replay (Wait: check how many tasks exist in `WfCommons` Montage/Seismic DAGs! If a DAG has only ~100–300 tasks, compressing the raw task durations directly might beat $r(m+n)$ labels!! Flag for `R34-REV`!), output-only max-plus matrix factorization, SVD/low-rank + residuals, additive row+column offsets.

### `Blind-4` (`R34-C1`: Contingent Bayesian Information Design under Correlated Backup Cache)
- **Published Classic Precedent**: **Kamenica & Gentzkow (AER 2011)** Bayesian persuasion / constrained information design; **Blackwell (1953)** comparison of experiments.
- **Recent Literature Status**: Web/arXiv checks through `2026-12-29` found general Bayesian persuasion + caching analogies, but NO paper isolating an exact 2×2 non-separable specialization-vs-majority-pooling reversal under equal-marginal correlated backup erasures (`00/11` vs `01/10`) that strictly beats Source-Only DP, Channel-Only lookup, and ANY Additive score.
- **Strongest Baselines**: Exhaustive 256-function binary encoder enumeration, best additive score, primary server answering via backup slots (critical architectural boundary!).

### `Blind-5` (`R34-D2`: Shapley–Shubik Assignment Markets & 3-Way Submodular Substitution on Tandem Mass Spectra)
- **Abstract Verified Preprints**: **SpectraNet** ([arXiv:2612.17756v1](https://arxiv.org/abs/2612.17756v1), Dec 10, 2026) & **Four-Branch Contrastive Metabolite ID** ([arXiv:2612.30890v1](https://arxiv.org/abs/2612.30890v1), Dec 18, 2026). Neither studies substitution-aware bit allocation for one-to-one spectral matching compression.
- **Published Classic Precedents**: **Shapley & Shubik (IJGT 1972)** assignment game; **Lehmann, Lehmann & Nisan (2006)** combinatorial auctions with submodular valuations; **Teleman et al. (Anal. Chem. 2014)** MS-Numpress spectral compression.
- **Strongest Baselines**: Static average realized matching-contribution ranking (computed from training optimal matchings!), delta-coded m/z + log-intensity quantization, MS-Numpress, quantized similarity vectors.

### `Blind-6` (`R34-B2`: Reach-Avoid Viability Decoding for Progressive Executable Action Generation)
- **Published Classic Precedents**: **Fisac et al. (2015 / IEEE TAC)** reach-avoid differential games ([arXiv:1410.6445](https://arxiv.org/abs/1410.6445)); **Chatterjee, Doyen & Henzinger (2007)** imperfect-information parity/reachability games ([arXiv:0706.2619](https://arxiv.org/abs/0706.2619)).
- **Recent Literature Status**: No paper found uniting nonanticipative belief-state winning-set viability $\exists\pi\forall w$ with progressive-bitstream generative action decoding under delayed goal-disambiguation bits.
- **Strongest Baselines**: Generator-free belief-state AND–OR planner at identical node-expansion budget (lethal!), posterior expected-cost DP with rejection, 1-step legality mask, equal-bit protection prioritizing goal bits.

### `Blind-7` (`R34-D3`: Clinical Decision Curves & Displacement-Threshold Weighted Interval Scheduling)
- **Published Classic Precedents**: **Vickers & Elkin (Med. Decis. Making 2006)** decision curve analysis; **Kleinberg & Tardos** weighted interval scheduling; **Lu, Kim & Pearlman (IEEE TBME 2000)** ECG wavelet-SPIHT compression.
- **Recent Literature Status**: No paper found formulating displacement-threshold probability quantization ($\tau_i = t + W(A\setminus\{i\}) - W(A\setminus N[i])$) for non-nested post-transmission interval scheduling under unknown threshold $t$ and availability mask $A$.
- **Strongest Baselines**: Entropy-coded nonuniform probability quantization directly optimized for expected review utility + exact receiver-side weighted interval scheduling (lethal!), delta-coded event indices, ECG wavelet-SPIHT + frozen scorer.

---

## 3. Public Dataset Availability & Metadata Audit (Zero Data Downloaded)

| Candidate | Official Public Dataset | HTTP `HEAD` / API Status | Verified Size & License | Independent Source Unit & Zero-Install Readiness |
|---|---|---|---|---|
| `Blind-1` (`R34-C2`) | [UCI HAR Smartphones](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) | **`HTTP 200 OK`** | ~61 MB ZIP · CC BY 4.0 | Human participant (`30` subjects, built-in subject-disjoint train/test); 100% zero-install (`sklearn`/`numpy`) |
| `Blind-2` (`R34-D1`) | [NOAA ETOPO 2022 60s GeoTIFF](https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/60s_surface_elev_gtif/ETOPO_2022_v1_60s_N90W180_surface.tif) | **`HTTP 200 OK`** | **`465.97 MB`** · Public Domain | Geographically buffered land macroregions; 100% zero-install (`tifffile`/`scipy`) |
| `Blind-3` (`R34-A3`) | [WfCommons Pegasus v1.4 (Zenodo 7865734)](https://zenodo.org/records/7865734) | **`HTTP 200 OK`** | **`10.66 MB`** ZIP · Open | Complete workflow execution trace (grouped by workflow family); 100% zero-install (`json`/`networkx`) |
| `Blind-4` (`R34-C1`) | [UCI Optdigits](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip) | **`HTTP 200 OK`** | ~1.5 MB ZIP · CC BY 4.0 | Digit image / writer-disjoint train vs test (`5,620` samples); 100% zero-install (`sklearn`/`numpy`) |
| `Blind-5` (`R34-D2`) | [MassBank Europe 2026.03 (Zenodo 19073053)](https://zenodo.org/records/19073053) | **`HTTP 200 OK`** | **`239.60 MB`** ZIP · CC BY 4.0 | First InChIKey molecular connectivity block; 100% zero-install (`scipy.optimize.linear_sum_assignment`) |
| `Blind-6` (`R34-B2`) | [DeepMind Boxoban Levels](https://github.com/google-deepmind/boxoban-levels) | **`HTTP 200 OK`** | Few MB text levels · Apache 2.0 | Original puzzle (deduplicated under D4 symmetry); 100% zero-install |
| `Blind-7` (`R34-D3`) | [MIT-BIH Arrhythmia v1.0.0 (PhysioNet)](https://physionet.org/static/published-projects/mitdb/mit-bih-arrhythmia-database-1.0.0.zip) | **`HTTP 200 OK`** | **`77.03 MB`** ZIP · ODC-BY 1.0 | Patient (`47` patients / `48` records; `201` & `202` grouped); note `wfdb` not preinstalled (binary Format 212 parser is ~30 lines pure numpy!) |
