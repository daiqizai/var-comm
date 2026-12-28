# Round 33 Deduplication, Literature Verification & Public Dataset Audit (`R33-DEDUP`)

- **Cycle / Round**: Cycle 9 · Round 33 (Broad Exploration with Fresh Research Objects & Decision Variables)
- **Inputs**: 12 independent cleanroom `--effort xhigh` proposals from [R33_A.md](../proposals/R33_A.md), [R33_B.md](../proposals/R33_B.md), [R33_C.md](../proposals/R33_C.md), [R33_D.md](../proposals/R33_D.md)
- **Literature Search Scope**: Executed via `literature-search-arxiv` rate-limited scripts (8 arXiv API queries through `2026-12-29`, 5 closest recent arXiv papers verified from **full HTML text**, plus web-verified classic precedents and zero-download HTTP `HEAD` / API tree dataset audits).

---

## 1. Historical Deduplication Matrix (12 Proposals vs R1–R32 Archive -> 7 Blind Candidates)

| Raw ID | Layer & Object | Decision Variable | Historical Overlap Check (R1–R32) | Disposition & Blind ID |
|---|---|---|---|---|
| `R33-C3` | L2 · Interactive multi-hop LLM retrieval (`HotpotQA` / `MuSiQue`) | Speculate on hop-2 query at $t=1$ vs wait for hop-1 evidence under identical marginal AND sum latency | **100% Novel** (distinct from `R2-P3`/`R4-C3` which altered arrival mean/variance; here $D_1, D_2, D_1+D_2$ are strictly identical!) | **SELECT -> `Blind-1`** |
| `R33-B3` | L1 · Parametric CAD constraint graphs (`SketchGraphs`) | Joint minimum-expected-edit-error partition decoding vs marginal thresholding + transitive closure at identical displayed geometry | **100% Novel** modality & mechanism across all 32 rounds | **SELECT -> `Blind-2`** |
| `R33-A1` | L1 · Long-video identity permutations (`DanceTrack`) | Non-commuting swap-history compression ($S_n$ topology) under partial identity loss | **100% Novel** (no prior non-Abelian permutation / ID-switch coding) | **SELECT -> `Blind-3`** |
| `R33-D2` | L1 · Sports event streams (`StatsBomb Open Data`) | Pre-query bit-budgeted provenance / minimal hitting-set compression for post-hoc 2-entity exclusions | **100% Novel** across all 32 rounds; zero-GPU public JSON feasible | **SELECT -> `Blind-4`** |
| `R33-C1` | L2 · Streaming point tracking (`TAP-Vid`) | Allocate 8-bit packet 0 to present position vs predictive motion under equal-mean correlated correction drops | **New decision variable** (note: 2nd-order `00/11` vs `01/10` burst correlation, weaker moment-matching than `R22` 3rd-order) | **SELECT -> `Blind-5`** |
| `R33-A2` | L1 · Multi-candidate code repair (`HumanEval+`) | Set-intersection execution certification under asymmetric `10:1` / `1:10` false-approval cost | **Fresh** beyond `R12-C1` `BFCL-V3` (multi-candidate pool intersection vs single-call schema) | **SELECT -> `Blind-6`** |
| `R33-C2` | L2 · Decentralized 3-agent team coordination (`GRF 3v1`) | Simultaneous commit vs autonomous fallback under odd vs even broadcast parity ($\mathcal{O}$ vs $\mathcal{E}$) | **Partial channel-family overlap with `R22/R24`** (identical 3rd-order parity masks), BUT brand-new decentralized simultaneous game decision structure | **SELECT -> `Blind-7`** (flag parity-mask isomorphism & Email Game!) |
| `R33-D3` | L1 · 1D Burgers PDE (`PDEBench`) | Signed adjoint $e_S^\top J^\top J e_S$ subset refinement | **Near-duplicate of `R30-P1` / `R32-C2`** (same Burgers PDE + signed Jacobian cancellation already audited & closed) | **EXCLUDE (Dedup)** |
| `R33-A3` | L1 · 4-node navigation progressive code (`R2R`) | First-packet `1+3` vs `2+2` progressive split | **Classic Equitz–Cover (1991) + `R8-C1`** family; 1-parameter static split solves toy witness | **EXCLUDE (Dedup/Classic)** |
| `R33-B2` | L1 · Masked video receiver (`CATER`) | Retain vs reset latent gap reconstruction after suffix arrives | **Modality swap of `R29-P1`** (speech self-conditioning hysteresis after burst erasure); heavy video-gen compute | **EXCLUDE (Dedup)** |
| `R33-B1` | L1 · Audiovisual speech (`GRID`) | Correlated vs independent donor replacement calibration ceiling | **Overlaps `R1-P3` / `R31-Blind-3`**; exact mixture posterior is 1-parameter shrinkage $(1-\epsilon)q_0+\epsilon\pi_d$ | **EXCLUDE (Dedup/Trivial)** |
| `R33-D1` | L1 · Active robot navigation (`MiniGrid`) | Inspection-aware target pairing under 1 bit | Fresh, but 4-room witness solved by simple visibility-pairing heuristic; deprioritized behind sharper 7 | **DEFER (Lower priority)** |

---

## 2. Near-2-Year & Classic Literature Verification (Status Explicitly Tagged)

### `Blind-1` (`R33-C3`: Interactive Two-Hop Retrieval under Identical-Sum Cyclic Latency)
- **Full-Text Verified Preprint**: **Kumar et al. (Microsoft, Dec 21, 2026)**, *"Are We Done with Multi-Hop RAG? An Evidence-Ladder Audit of Five QA Benchmarks"*, [arXiv:2612.35738v1](https://arxiv.org/html/2612.35738v1) (`FULL HTML VERIFIED`).
  - **Critical Overlap / Dataset Warning**: Proves that **`HotpotQA`, `NQ`, and `PopQA` are retrieval-saturated** — the strongest multi-hop pipeline beats dense top-5 by **at most `3.5` verified F1**, and questions explicitly naming all evidence passages show zero detectable gain! Genuine un-shortcuttable serial multi-hop headroom (`16–19 F1`) survives on **`MuSiQue`** and **`2WikiMultiHopQA`**.
  - **Substantial Difference**: `2612.35738v1` audits static offline retrieval headroom; it does NOT study deadline-constrained stopping or cyclic conditional delay ordering $(D_1,D_2)$ holding both marginals and $D_1+D_2$ strictly identical.
- **Abstract Verified Preprints**: **MAGNET** ([arXiv:2612.16618v1](https://arxiv.org/abs/2612.16618v1), Dec 10, 2026 — evidence-conditioned state tracking for multi-hop QA) & **ROPE** ([arXiv:2612.15038v1](https://arxiv.org/abs/2612.15038v1), Dec 9, 2026 — parallel KG evidence orchestration). Neither addresses equal-sum cyclic latency inversion.
- **Strongest Comparable Baselines**: Optimal channel-blind dynamic program, equal-budget parallel top-2 retrieval, latency-only lookup table, server-side query chaining.

### `Blind-2` (`R33-B3`: Editable Parametric CAD Transitive-Closure Hallucination)
- **Full-Text Verified Preprint**: **Wang et al. (Dec 10, 2026)**, *"VeriReconFormer: Primitive–Feature Decoupling with Explicit Topology and Length for B-Rep to CAD Sequence Reconstruction"*, [arXiv:2612.16564v1](https://arxiv.org/html/2612.16564v1) (`FULL HTML VERIFIED`).
  - **Overlap / Difference**: Targets editable CAD sequence reconstruction from 3D B-Rep (`+5.45 pp` sequence match on VeriBRep), optimizing sequence-level match and topology rather than zero-visual-change edit propagation induced by marginal thresholding + transitive closure on equivalence constraints.
- **Published Classic Precedents (Web/Abstract Verified)**:
  - **Seff et al. (NeurIPS 2020)**, *SketchGraphs* ([arXiv:2007.08506](https://arxiv.org/abs/2007.08506)) & **Seff et al. (ICLR 2022)**, *Vitruvion: A Generative Model of Parametric CAD Sketches* ([arXiv:2109.14124](https://arxiv.org/abs/2109.14124)) — autoregressive pointer-network constraint prediction evaluated by NLL (`~18.7` bits/sketch) and constraint accuracy, NOT non-transitive marginal closure vs minimum-expected-edit-error partition decoding.
  - **Bansal, Blum & Chawla (Machine Learning, 2004)**, *Correlation Clustering* — the minimum-expected-pairwise-edit-error objective $R(P)=\sum_{i<j}[(1-p_{ij})\mathbf{1}_{i\sim j} + p_{ij}\mathbf{1}_{i\not\sim j}]$ IS mathematically exact **probability-weighted Correlation Clustering / Consensus Clustering**! Must test whether this is merely standard correlation-clustering post-processing on CAD endpoints OR genuinely reveals a major real-world CAD editability failure in quantized communication.
- **Strongest Comparable Baselines**: Globally tuned marginal threshold + transitive closure, discriminative GNN + correlation clustering, conservative zero-inferred-tie decoder.

### `Blind-3` (`R33-A1`: Non-Commuting Long-Video Identity Swap Coding)
- **Abstract Verified Preprints**: **Temporal Prediction & Perception-Guided Compression of Roadside LiDAR Features** ([arXiv:2612.39400v1](https://arxiv.org/abs/2612.39400v1), Dec 23, 2026), **Labelled Multi-Object Fusion for Distributed Tracking** ([arXiv:2611.39539v1](https://arxiv.org/abs/2611.39539v1), Nov 29, 2026), **MOTIP2** ([arXiv:2610.10391v1](https://arxiv.org/abs/2610.10391v1), Oct 7, 2026). None studies finite-bit compression of non-commuting swap permutations ($S_n$) beating linear XOR codes under partial-identity distortion.
- **Published Dataset Precedent**: **Sun et al. (CVPR 2022)**, *DanceTrack* ([arXiv:2111.14690](https://arxiv.org/abs/2111.14690)).
- **Strongest Comparable Baselines**: Exhaustive $2\times 3$ linear XOR codes, raw event selection, direct end-of-window permutation compression (Wait: if the sender already knows the final permutation $\pi \in S_n$, compressing $\pi$ directly with $B$ bits may completely bypass encoding intermediate crossing bits $x, y, z$!! Flag for blind review!).

### `Blind-4` (`R33-D2`: Provenance Semirings & Resilience Coding for Post-Hoc Exclusion Queries)
- **Full-Text Verified Published/Accepted Paper**: **Chen & Chen (WSDM 2027 Context4Agents Oral, Dec 24, 2026)**, *"Decomposing the Residue of Deletion Requests in Agent Memory"*, [arXiv:2612.41075v1](https://arxiv.org/html/2612.41075v1) (`FULL HTML VERIFIED`).
  - **Overlap / Difference**: Decomposes post-deletion recoverability in LLM agent memory into derived lineage vs independent support; does NOT study bit-budgeted pre-query compression of minimal hitting sets for arbitrary future multi-entity exclusions.
- **Abstract Verified Preprint**: **Lightfoot** ([arXiv:2611.11010v4](https://arxiv.org/abs/2611.11010v4), Nov 7, 2026) — exact model-free document deletion in GraphRAG.
- **Published Classic Precedents**: **Green, Karvounarakis & Tannen (PODS 2007)** provenance semirings; **Freire et al. (PVLDB 2015)** database resilience ([arXiv:1507.00674](https://arxiv.org/abs/1507.00674)).
- **Strongest Comparable Baselines**: Entropy-coded raw intermediary pairs, compressed possession logs, directly compressed query-answer bitmap (`zlib`/Roaring/arithmetic coding of the boolean table over all $\binom{N}{2}$ exclusions!).

### `Blind-5` (`R33-C1`: Streaming Point Tracking Position-vs-Motion Horizon under Correlated Correction Drops)
- **Full-Text Verified Preprint**: **Zhang & Su (Dec 16, 2026)**, *"Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures"*, [arXiv:2612.26515v1](https://arxiv.org/html/2612.26515v1) (`FULL HTML VERIFIED`).
  - **Overlap / Difference**: Optimizes finite-alphabet semantic quantizers + fallback via Lyapunov excess-drift matrices under memoryless erasure rates (noting median first-exit time of 1 transition limits multi-step persistence); does NOT isolate equal-mean correlated double-erasure channels switching present localization vs predictive motion primitives.
- **Published Dataset Precedent**: **Doersch et al. (NeurIPS 2022)**, *TAP-Vid* ([tapvid.github.io](https://tapvid.github.io/)).
- **Strongest Comparable Baselines**: Universal 8-bit joint position+motion codebook, constant-velocity extrapolation + 8-bit residual, channel-only 2-entry switch, equal-bit repetition/FEC/interleaving.

### `Blind-6` (`R33-A2`: Asymmetric Execution Certificates for Multi-Candidate Code Repair)
- **Abstract Verified Preprints**: **Verified but Vacuous** ([arXiv:2611.05590v1](https://arxiv.org/abs/2611.05590v1), Nov 3, 2026 — 3 failure surfaces of LLM verified code generation), **PV-Decoding** ([arXiv:2610.24722v1](https://arxiv.org/abs/2610.24722v1), Oct 17, 2026). None studies finite-bit lossy source coding of multi-candidate pass/fail vectors under asymmetric false-approval risk.
- **Published Dataset Precedent**: **Liu et al. (NeurIPS 2023)**, *EvalPlus / HumanEval+* ([arXiv:2305.01210](https://arxiv.org/abs/2305.01210)).
- **Strongest Comparable Baselines**: Best static set-certificate lookup table, raw verdict subset selection, linear XOR codes, sending single highest-prior passing candidate index (`2` bits identifies 1 guaranteed-passing candidate out of 4 with **0 false approvals**!! Wait — check if sending a 2-bit index of *one* passing candidate achieves `0` false approval and only `1/4` false rejection, or even better with the exact 4-message partition!).

### `Blind-7` (`R33-C2`: Decentralized Multi-Agent Commitment under Equal-Pairwise Higher-Order Broadcast Parity)
- **Full-Text Verified Preprint**: **Aydın & Ceran (Jun 8, 2026)**, *"MASK: Multi-Agent Semantic K-Scheduling for Risk-Sensitive 6G Robotics"*, [arXiv:2606.11249v1](https://arxiv.org/html/2606.11249v1) (`FULL HTML VERIFIED`).
  - **Overlap / Difference**: Schedules top-$K$ agents under hard access caps and independent erasures; does NOT isolate equal-individual & equal-pairwise delivery statistics with flipped 3rd-order odd/even broadcast parity.
- **Published Classic Precedent**: **Rubinstein (AER 1989)**, *The Electronic Mail Game* & **Halpern & Moses (JACM 1990)** common knowledge under lossy links.
- **Strongest Comparable Baselines**: Best fixed decentralized policy (CTDE), shared-randomness prearranged plays, parity-only 1-bit lookup table, implicit visual motion coordination.

---

## 3. Public Dataset Availability & Feasibility Audit (Zero Data Downloaded)

| Dataset (Candidate) | Official Source Verified | HTTP `HEAD` / API Status | Size & Feasibility | Licensing / Split Risks |
|---|---|---|---|---|
| **StatsBomb Open Data** (`Blind-4`) | [github.com/statsbomb/open-data](https://github.com/statsbomb/open-data) | **`HTTP 200`** (`WC2018` `114.5 KB`, `WC2022` `119.1 KB` match lists; event JSONs ~1–2 MB/match) | **Immediately CPU feasible** (`64+64=128` matches, independent unit = match) | StatsBomb Open Data public license (attribution required, non-commercial research OK); must split cleanly by match/tournament (`WC2018` dev vs `WC2022` sealed holdout!) |
| **EvalPlus `HumanEval+`** (`Blind-6`) | [huggingface.co/datasets/evalplus/humanevalplus](https://huggingface.co/datasets/evalplus/humanevalplus) | **`HTTP 200`** (`test.jsonl` `11.45 MB`) | Problems lightweight, **BUT pre-generated multi-candidate LLM solutions are NOT bundled** (must generate or fetch public leaderboard submissions) | Independent unit = programming problem (`164` problems); note `2`-bit candidate pool is tiny unless evaluated across realistic pool sizes `K` |
| **SketchGraphs** (`Blind-2`) | [sketchgraphs.cs.princeton.edu](https://sketchgraphs.cs.princeton.edu/sequence/sg_t16_validation.npy) | **`HTTP 200`** (`sg_t16_validation.npy` `211.1 MB`, `sg_t16_test.npy` `209.3 MB`) | **Very feasible** (~211 MB validation file contains hundreds of thousands of real CAD sketches with ground-truth coincidence graphs; pure CPU/light GPU!) | Must group sketches by source Onshape document ID if available (check whether `sg_t16` retains document IDs or strips them — README notes sequence format strips some unique IDs!) |
| **HotpotQA / MuSiQue** (`Blind-1`) | CMU `502 Bad Gateway`; HF `hotpotqa/hotpot_qa` **`HTTP 200`** (`165 MB × 2` train, `27.6 MB` test) | HF Parquet accessible; **CMU mirror down** | Feasible on HF, **HOWEVER `2612.35738v1` proves `HotpotQA` is retrieval-saturated (`<= 3.5 F1`); `MuSiQue` / `2WikiMultiHopQA` strongly preferred!** | Must group by overlapping bridge entities/documents; needs local retriever + reader without gold-title leakage |
| **DanceTrack** (`Blind-3`) | [huggingface.co/datasets/noahcao/dancetrack](https://huggingface.co/datasets/noahcao/dancetrack) | **`HTTP 200`** (train/val zip archives are multi-GB, e.g. `3.68 GB` chunk; `gt.txt` annotations bundled inside) | Heavy download if full video frames required; check if standalone `gt.txt` track annotations exist without pulling GBs of RGB frames | `40` train + `25` val public videos (`35` test unpublic); independent unit = video |
| **TAP-Vid** (`Blind-5`) | [github.com/google-deepmind/tapnet](https://github.com/google-deepmind/tapnet) | **`HTTP 200`** (README `22.9 KB`; `DAVIS` has only `30` videos!) | Small `DAVIS` (`30` videos) severely limits video-cluster statistical power | Independent unit = video; needs real point-tracker or trajectory ground-truth extraction |
| **Google Research Football** (`Blind-7`) | [grf-marl.readthedocs.io](https://grf-marl.readthedocs.io/en/latest/handbooks/scenarios.html) | Documentation live; **`gfootball` C++ engine NOT installed locally** | Requires heavy C++/SDL2/Boost build + MARL training (`academy_3_vs_1_with_keeper`) | High engineering risk; synthetic game wrapper alone cannot establish real MARL value |
