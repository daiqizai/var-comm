# Round 25 (Cycle 7 · R1) Deduplication & 2024–2026 Literature Audit

- **Skill Used**: `literature-search-arxiv` (sequential 3.5s rate-limited queries + full-text HTML downloads).
- **Clean-Room Inputs**: `16` proposals across `R25-A` (`4`), `R25-B` (`4`), `R25-C` (`4`), `R25-D` (`4`).
- **Full-Text Verified Closest Papers (HTML downloaded & parsed)**:
  1. [https://arxiv.org/abs/2605.24843v1](https://arxiv.org/abs/2605.24843v1) — Bi et al., *Adversarial Error Correction for Visual Autoregressive Generation* (`AID-VAR`, 2026-05-24, preprint, full text verified).
  2. [https://arxiv.org/abs/2607.09803v1](https://arxiv.org/abs/2607.09803v1) — Petrova & Vejsiu, *Spectral Origins of the Self-Correction Blind Spot in Autoregressive Generation* (`SPARC`, 2026-07-09, preprint, full text verified).
  3. [https://arxiv.org/abs/2610.34697v1](https://arxiv.org/abs/2610.34697v1) — Jeon, Hwang & Lim, *Semantic Transferability of Generative Rate–Distortion–Perception Systems* (2026-10-26, preprint, full text verified).
- **Additional Abstract-Verified Papers (2024–2026)**:
  - [https://arxiv.org/abs/2612.32835v1](https://arxiv.org/abs/2612.32835v1), [https://arxiv.org/abs/2608.07948v1](https://arxiv.org/abs/2608.07948v1), [https://arxiv.org/abs/2612.18026v1](https://arxiv.org/abs/2612.18026v1), [https://arxiv.org/abs/2611.18053v1](https://arxiv.org/abs/2611.18053v1) (`InfiHall-Bench`), [https://arxiv.org/abs/2611.38320v1](https://arxiv.org/abs/2611.38320v1), [https://arxiv.org/abs/2610.25041v1](https://arxiv.org/abs/2610.25041v1), [https://arxiv.org/abs/2607.17232v1](https://arxiv.org/abs/2607.17232v1), [https://arxiv.org/abs/2607.09496v1](https://arxiv.org/abs/2607.09496v1), [https://arxiv.org/abs/2612.28386v1](https://arxiv.org/abs/2612.28386v1), [https://arxiv.org/abs/2612.12532v1](https://arxiv.org/abs/2612.12532v1), [https://arxiv.org/abs/2401.16853v1](https://arxiv.org/abs/2401.16853v1), [https://arxiv.org/abs/2612.13418v1](https://arxiv.org/abs/2612.13418v1), [https://arxiv.org/abs/2612.40544v1](https://arxiv.org/abs/2612.40544v1).

## 1. Rejected at Historical Deduplication / Feasibility Screen (8 of 16)

| Source ID | Proposal Summary | Reason for Pre-Review Dedup Rejection |
|---|---|---|
| `R25-C1` | Neural MDC under correlated vs alternating erasures | Duplicate of R5/R6/R21 `Blind-5` (Goyal MDC + non-refinable switching + MDS repetition, Laws 1 & 5). |
| `R25-C2` | Correlated noise `ρ=±0.8` on bitemporal `LEVIR-CD` change detection | Direct duplicate of R6-P2 / Law 7 (`LEVIR-CD` bitemporal cross-correlation & sum-difference whitening). |
| `R25-C3` | Adaptive semantics of 1 feedback bit across 3 stream regimes | Direct duplicate of R22 `Blind-5` (`R22-C2` 1-bit feedback partition across 3 intents/streams). |
| `R25-C4` | Channel-aware sequential stopping under persistent vs alternating Markov loss | Covered by R1–R4 & R15–R16 (Laws 2 & 15: pilotless causal Markov CSI + empirical 1-step VoI). |
| `R25-A4` | Pairwise non-additive road-graph updates on SpaceNet 3 | Conceptual duplicate of R18 (`SRTM1` path bottlenecks) & R24-C2 (`Warframe` 3D reachability supermodularity), plus trivial `32,640`-pair brute-force graph search. |
| `R25-B1` | Contextual prior override vs observation bottleneck on synthetic CLEVR | Overlaps R19 VLM prior-override / R21 `Blind-2` diffusion symmetry capture; requires training paired synthetic counterfactual adapters before verifying effect on real frozen models. |
| `R25-D1` | Perceptual cue trading in speech prosody | Requires new human-subject perceptual experiments (unverifiable autonomously) + faces 1-bit binary focus-label shortcut. |
| `R25-D2` | Affine-arithmetic dependency compression of spreadsheets | Classic lossless formula-graph + entropy-coded primitive serialization mirrors R12 offline shared-dictionary crush (`83.3%`). |

## 2. Anonymized Blind Candidates Advancing to `R25-REV` (7 Distinct Candidates; 8 Merged into 7)

| Blind ID | Origin (Hidden from Reviewer) | Layer | Closest Literature & Substantive Difference |
|---|---|---|---|
| **`Blind-1`** | `R25-A3 + R25-B2` (Merged) | L1 | `2605.24843v1` (`AID-VAR`, full text) studies unconditional ImageNet FID drift + GAN correction; `2611.18053v1` (`InfiHall-Bench`, abstract) benchmarks T2I AR hallucination. **Gap**: Neither runs the causal 2×2 separation of autoregressive conditioning propagation (`H1`) vs VQ-VAE residual-accumulator spatial entanglement (`H2`) under communication-injected coarse-token substitution vs explicit erasure on frozen `VAR-d16`. |
| **`Blind-2`** | `R25-A1` | L1 | `2607.09496v1` (abstract) & classic event-triggered/censored estimation. **Gap**: Tests whether *shared randomized threshold offsets* before Top-K selection unlock usable omitted-cell inequality constraints over identical transmitted packets vs deterministic Top-K Bayesian decoding & classical transform coding. |
| **`Blind-3`** | `R25-B3` | L1+L2 | `2612.28386v1`, `2612.12532v1` (abstracts). **Gap**: Isolates hard-decision token decoding vs exact 2-hypothesis soft-channel marginalization in frozen neural speech/audio generative uncertainty calibration, directly competing against a single-pass temperature-scaled classifier fed packet reliability + candidate disagreement. |
| **`Blind-4`** | `R25-B4` | L1 | `2610.34697v1` (full text) & RDPC literature (`Blau & Michaeli`, `Zhang/Salehkalaibar/Chen`). **Overlap risk**: Finite-alphabet LP over observation-output couplings at fixed marginal $P(\hat X)=P(X)$ and distortion $D$ directly instantiates RDPC theory; novelty depends strictly on whether it exposes avoidable coupling hallucination in a *real* neural generative receiver above posterior class-MAP representative selection. |
| **`Blind-5`** | `R25-A2` | L1+L2 | `2401.16853v1` (abstract) & classic common/subtractive dither quantization. **Gap**: Tests exact positive/independent/negative stochastic-rounding coupling (`u, u` vs `u, v` vs `u, 1-u`) at strictly equal marginal 2D distortion & bits for 3D stereo triangulation; risk that common dither cancels disparity error ONLY modulo step phase $\Delta$ and can worsen worst-case phase differences. |
| **`Blind-6`** | `R25-D3` | L1+L2 | Lynch (1992) pushing motion cones; `2303.08232v2` (abstract). **Gap**: Tests whether equal-Euclidean-error action quantization causes discontinuous closed-loop failure specifically when crossing the physical sticking/sliding motion-cone boundary (shifting with manipulated friction $\mu$), competing against a 2-bit mode label + scalar quantizer + Jacobian allocation. |
| **`Blind-7`** | `R25-D4` | L1+L2 | `2612.13418v1`, `2612.40544v1` (abstracts, pure graph theory). **Gap**: Transfers bipartite matching forcing sets to video multi-object identity recovery across erasure bursts; faces lethal classical baseline of directly entropy-coding the feasible matching index conditional on the receiver's candidate graph. |
