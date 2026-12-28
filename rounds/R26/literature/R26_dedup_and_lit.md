# Round 26 (Cycle 7 · R2: Cross-Domain Mechanism Transfer) Deduplication & 2024–2026 Literature Audit

- **Skill Used**: `literature-search-arxiv` (sequential 3.5s rate-limited queries + HTML full-text verification).
- **Clean-Room Inputs**: `16` cross-domain transfer proposals across `R26-A` (`4`), `R26-B` (`4`), `R26-C` (`4`), `R26-D` (`4`).
- **Full-Text Verified Closest Papers (HTML downloaded & parsed)**:
  1. [https://arxiv.org/abs/2609.36441v1](https://arxiv.org/abs/2609.36441v1) — *Perception-Inspired Bayesian Causal Fusion for Audiovisual Source Localization* (2026-09-29, Aalto/KAIST/FAU, preprint, full text verified — **HIGH OVERLAP / DIRECT PREEMPTION OF `R26-B4`!**).
  2. [https://arxiv.org/abs/2603.29862v2](https://arxiv.org/abs/2603.29862v2) — *Salted Fisher Information for Hybrid Systems* (2026-03-31, preprint, full text verified — derives Salted Fisher Information Matrix unifying continuous flows with discrete saltation-matrix event-time sensitivities).
  3. [https://arxiv.org/abs/2612.40184v1](https://arxiv.org/abs/2612.40184v1) — *A reliability score for Gaia DR4 asteroid rotation periods: period doubling and scanning-law aliases* (2026-12-24, preprint, full text verified).
- **Abstract-Verified Papers (2024–2026)**:
  - [https://arxiv.org/abs/2612.09137v1](https://arxiv.org/abs/2612.09137v1) (*Empowerment in Hybrid Dynamical Systems*, 2026-12-05),
  - [https://arxiv.org/abs/2612.34507v1](https://arxiv.org/abs/2612.34507v1), [https://arxiv.org/abs/2610.40577v2](https://arxiv.org/abs/2610.40577v2), [https://arxiv.org/abs/2606.29862v1](https://arxiv.org/abs/2606.29862v1), [https://arxiv.org/abs/2612.31885v1](https://arxiv.org/abs/2612.31885v1), [https://arxiv.org/abs/2612.23520v1](https://arxiv.org/abs/2612.23520v1).

## 1. Rejected at Historical Deduplication / Feasibility Screen (9 of 16)

| Source ID | Proposal Summary | Reason for Pre-Review Rejection |
|---|---|---|
| `R26-A1` & `R26-D3` | CEGAR road-map tile refinement & percolation-critical satellite road patches | Direct duplicates of R18 (`SRTM1` path bottlenecks) & R24-C2 (`Warframe` 3D conservative block connectivity). |
| `R26-A3` | Visual peripheral crowding omission | Explicitly requires human psychophysics observer trials ("Essential validation: Human observers under controlled fixation"). |
| `R26-A4` | Collective ambiguity pinning for MOT identity anchors | Direct duplicate of R25 `Blind-7` (`R25-D4`, killed `15/40` — shared-graph sequential permutation coding dominates `3×–6×`). |
| `R26-B1` | Counterfactual null-space auditing on CLEVR | Overlaps R1-P3 / R2-P2 / R21 `Blind-4` and requires rendering synthetic CLEVR counterfactual twins. |
| `R26-C1` | Real-options AI deferral under 3rd-order outage parity (`E` vs `O`) | Direct duplicate of our own R22 `Blind-6` / R24-C1 / Law 22 (exact same 3-packet equal-1st-&-2nd-moment `P(000)` channel!). |
| `R26-D2` | Auditory continuity illusion / phonemic restoration on Whisper | Direct duplicate of R22 `Blind-3` (`R22-B2` Whisper auditory continuity illusion). |
| `R26-C4` | MNAR informative missingness on HAR / PAMAP2 | Requires synchronized real physical motion + RF packet-loss traces; synthetic label-coupled erasures constitute leakage, and a 1-bit protected motion flag trivially bypasses it. |
| `R26-D4` | Motor efference copies for GUI agents (`MiniWoB++` / `Qwen2.5-VL-7B`) | Neither `BrowserGym`/`MiniWoB++` nor `Qwen2.5-VL-7B` is available locally; deferred pending browser-agent infrastructure. |

## 2. Anonymized Blind Candidates Advancing to `R26-REV` (7 Distinct Cross-Domain Candidates)

| Blind ID | Origin (Hidden) | Source Discipline & Layer | Closest Literature & Substantive Difference / Preemption Risk |
|---|---|---|---|
| **`Blind-1`** | `R26-D1` | Observational Astronomy · L1 (Video) | `2612.40184v1` (astronomy scanning-law aliases, abstract). **Gap**: Transfers matched-gap-histogram irregular schedules (`[4,8,4,8,4,8]` vs `[4,4,4,8,8,8]`) to bandwidth-limited `DINOv2` repetitive-action counting; must beat equal-byte uniform low-res higher-FPS video & 1D scalar motion-energy curves! |
| **`Blind-2`** | `R26-C3` | Bayesian Team Games · L2 (Channel-Adaptive Distributed AI) | `2612.34507v1`, `2610.40577v2` (MoE routing, abstracts). **Gap**: Exact-2-of-4 reception-count-matched correlated multicast (`|S|≡2`, worker marginals `p=0.50`) flipping specialist assignment `AABB` vs `ABAB` (`+8.75 pp` analytical gain); must beat compute-matched universal/generalist models & equal-byte multicast coding! |
| **`Blind-3`** | `R26-C2` | Sequential Experimental Design · L2 (Channel-Adaptive Active Learning) | `2606.29862v1`, `2511.06658v2` (abstracts). **Gap**: Identical forward (`0.50`) and return (`0.50`) marginals, changing ONLY conditional return coupling `q = P(return | uplink) = 0.90 vs 0.10`, flipping optimal first query from branching (middle) to non-adaptive (extreme); must beat compact contingent query-tree delegation! |
| **`Blind-4`** | `R26-B3` | Automated Program Repair · L1 (Structured Documents) | `2612.31885v1` (abstract). **Gap**: Minimal-conflict arithmetic diagnosis + targeted visual-token reopening on receipts (`CORD`), competing against exact likelihood-weighted candidate-lattice constrained inference & confidence-ranked token repair. |
| **`Blind-5`** | `R26-B4` | Multisensory Psychophysics · L1+L2 (Multimodal Fusion) | **[2609.36441v1](https://arxiv.org/abs/2609.36441v1) (full text verified — SEVERE PREEMPTION!)**: Already implements plug-and-play Körding Bayesian causal inference common-cause gating on frozen audio-visual models without retraining. |
| **`Blind-6`** | `R26-A2` | Hybrid Dynamical Systems · L1 (Physical Simulation Coding) | `2603.29862v2` (*Salted Fisher Information*, abstract), `2612.09137v1`. **Gap**: Transfers saltation-matrix collision-time sensitivities to fixed-budget (`2,560`-bit) 32-sphere state compression; must beat zero-address uniform 13-bit quantization (`192×13 = 2,496 < 2,560` bits!) & finite-difference forward greedy! |
| **`Blind-7`** | `R26-B2` | Nonlinear Dynamical Systems · L1 (Iterative Generative Receivers) | `2612.23520v1` (abstract). **Gap**: Forward–reverse evidence-weight hysteresis loops separating multistable basin trapping (`H1`) from finite-iteration under-convergence (`H2`), competing against equal-budget multistart / posterior-mean smoothing. |
