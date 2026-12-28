# Round 29 Deduplication, Cross-Cycle Audit & Literature Verification (`R29-DEDUP`)

- **Cycle / Round**: Cycle 8 · Round 1 (`R29`, Broad Exploration across Layer 1 & Layer 2)
- **Clean-Room Inputs**: `16` independent proposals from `R29-A` (`A1..A4`), `R29-B` (`B1..B4`), `R29-C` (`C1..C4`), and `R29-D` (`D1..D4`), generated via `agy-codex --effort xhigh --read-only --ephemeral` in isolated empty cleanrooms with zero repository spoilers.
- **Literature Tools Used**: Rate-limited `literature-search-arxiv` (`arXiv API`, `>= 4 s` spacing; Terms of Use acknowledged in `.licenses/literature_search_arxiv_LICENSE.txt`) + direct full-text HTML/PDF verification (`7` papers downloaded and inspected in full text) + web verification.

---

## 1. Deduplication Against Complete R1–R28 History (`16 -> 7` Distinct Candidates)

| Clean-Room ID | Core Object & Mechanism | Historical Overlap / Verdict | Action |
|---|---|---|---|
| `R29-A4` | 2-packet survival correlation vs semantic complementarity $\Delta = U(I,T)-U(I)-U(T)+U(\varnothing)$ (`CIRR/CLIP4Cir`) | **Direct overlap** with `R1-P4` (`CoSurvival`) and `R22/R24-C1/R25-C1/R26-C1/R28-C1` (Law 22/24A, which already surpassed pairwise $\Delta$ to 3rd-order $\kappa_3$). | **Deduped (Reproduction)** |
| `R29-C1` | 2-packet correlation $P(11)=P(00)=q$ flipping repeat vs split attributes (`GQA`) | **Direct overlap** (pairwise 2nd-moment special case of `R22/R24-C1/R26-P1`). | **Deduped (Reproduction)** |
| `R29-C2` | 3-packet higher-order error dependence with identical BER & pairwise error rate flipping majority vs minority (`IAM/TrOCR`) | **Direct overlap** with `R22/R24-C1` (3rd-moment equal-1st/2nd-moment channel contrast) and `R18/R19` syndrome decoding. | **Deduped (Reproduction)** |
| `R29-B1` | Semantic plausibility suppresses contradictory channel LLR on receipts (`CORD-v2`) | **Heavy overlap** with `R1-P1` (`CORD-v2` factuality), `R1-P3` (prior-vs-evidence conflict), and `R13/R15` (`Donut/CORD`). | **Deduped / Deferred** |
| `R29-D1` | Human listener perceptual cue reweighting after low-bitrate speech codec duration errors | Requires live IRB human listening experiments (not executable in autonomous compute lab). | **Deferred (Human-Only)** |
| `R29-D3` | 1-bit ACK reverses optimal 2nd camera viewpoint (`Washington RGB-D`) | Modality/task overlaps heavily with `COIL-100`/`ALOI-VIEW` multi-view turntable object classification; preserve domain diversity in Cycle 8. | **Deferred (Domain Diversity)** |
| `R29-A3` | Anticipated 1-vs-8 frame channel outage reverses cooperative perception object priority (`V2V4Real`) | Genuinely distinct, but requires multi-GB LiDAR/PointPillar cooperative datasets; keep in backlog if lighter candidates fail. | **Deferred (Data Footprint)** |
| `R29-B4` | Diffusion trajectory sample consensus conceals abrupt collisions under burst vs dispersed erasures (`Kubric MOVi`) | Distinct video-dynamics angle, but closely shadowed by `R29-B2` (burst outage self-conditioning) and requires synthetic physics rendering or large MOVi downloads. | **Deferred (Backlog)** |
| **`R29-B3`** | **Posterior Fragmentation**: receiving an extra bit raises whole-scene MAP (`30% -> 50%`) while lowering MAP-extracted factual accuracy (`60% -> 50%`) under exact Bayes | **Novel vs R1–R28** (distinct from `R1-P1` RDP boundary and `R25-P1` AR noise bifurcation). | **Selected -> `R29-Cand-1`** |
| **`R29-C3`** | **Semantic Value of Waiting**: equal stationary-mean & equal current-CSI Markov persistence ($0.9$ vs $0.1$) reverses transmit-now vs wait-for-future-evidence | **Novel vs R1–R28** (evolving source + channel persistence stopping rule; distinct from static-source `R2-P3`/`R4-C3`). | **Selected -> `R29-Cand-2`** |
| **`R29-C4`** | **Forward–Reverse Correlation Implicit ACK**: $P(M=1\mid F=1)=r\in\{0.5,0.9\}$ at equal directional erasure rates reverses BOTH forward ordering and ACK-vs-intent feedback | **Novel vs R1–R28** (distinct from `R8-C1` free-ACK refinement & `R12-C1` tool calling). | **Selected -> `R29-Cand-3`** |
| **`R29-A1`** | **Confident Prior Substitution vs Uncertainty**: 12-bit sender patching on blurry scene text (`TextZoom` + `PARSeq` context-aware vs context-free) | **Novel vs R1–R28** (sender-side micro-bit factual repair targeting confident LM overrides vs entropy). | **Selected -> `R29-Cand-4`** |
| **`R29-B2`** | **Post-Outage Linguistic Self-Conditioning**: fixed acoustic encoder states + forced hallucination cache swap isolating AR decoder drift vs acoustic memory after `200–600 ms` outage | **Novel causal intervention vs R27-P1** (directly tests the retracted `R27` causal question via clean cache-injection + CTC/reset lethal baselines). | **Selected -> `R29-Cand-5`** |
| **`R29-D2 + R29-A2`** | **Semantically Coupled Quantization Errors (CRN/Antithetic Rounding)** for unknown downstream sum/difference arithmetic (`FinQA` / `PhysioNet Gait`) | **Novel vs R1–R28** (merged `A2+D2` identical mathematical mechanism; cross-domain high-risk low-cost). | **Selected -> `R29-Cand-6`** |
| **`R29-D4`** | **Atomic Semantic Visibility vs AoI Freshness**: withholding fresh partial updates prevents cross-version phantom states in changing multi-field GUI/event streams | **Novel vs R1–R28** (cross-domain database RAMP isolation -> semantic streaming; high-risk low-cost). | **Selected -> `R29-Cand-7`** |

---

## 2. Prior-Art & Full-Text Verification (`R29-Cand-1 .. R29-Cand-7`)

### `R29-Cand-1` (`R29-B3` · L1 · Posterior Fragmentation under Progressive Bit Refinement)
- **Closest Prior Works**:
  1. Freitag et al., *"Quality-Aware Decoding for Neural Machine Translation"* — [arXiv:2205.00978v1](https://arxiv.org/abs/2205.00978v1) (`Published / ACL 2022`; **abstract verified**). Establishes Minimum Bayes Risk (MBR) vs MAP decoding gap for fixed input sequences.
  2. Fang et al., *"INHerit-SG: Incremental Hierarchical Semantic Scene Graphs for Complex Embodied Retrieval"* — [arXiv:2602.12971v3](https://arxiv.org/abs/2602.12971v3) (`Preprint, Oct 2026`; **full-text HTML verified**). Builds incremental hierarchical scene graphs for embodied retrieval (`HM3DSem-SQR`).
  3. *"CycleVLA: Proactive Self-Correcting Vision-Language-Action Models via Subtask Backtracking and Minimum Bayes Risk Decoding"* — [arXiv:2601.02295v2](https://arxiv.org/abs/2601.02295v2) (`Preprint, Jan 2026`; **abstract verified**). Applies MBR decoding to VLA actions.
- **Overlap & Substantive Difference**: Prior MBR literature compares MAP vs MBR at a *fixed* observation/rate. None proves or empirically quantifies **progressive bit-refinement non-monotonicity**, where receiving an *exact additional refinement bit* increases whole-scene MAP accuracy (`30% -> 50%`) while *reducing* factual accuracy extracted from that MAP scene (`60% -> 50%`) due to nuisance-attribute posterior fragmentation.
- **Strongest Comparable Baseline**: Exact posterior-marginal fact decoding (or sampled MBR over $K$ posterior scenes) and a direct task-specific head trained at identical bitrate.
- **Ideal External Data**: `CLEVR` / `CLEVR-CoGenT` official scene graphs + real structured VQA / receipt graphs (`GQA` / `CORD` independent scene/template splits) rather than synthetic-only tables.

### `R29-Cand-2` (`R29-C3` · L2 · Value of Waiting for Semantic Information under Equal-Mean Markov Persistence)
- **Closest Prior Works**:
  1. Soleymani, Assaad & Baras, *"Remote State Estimation over Unreliable Channels with Unreliable Feedback: Strategies and Limits"* — [arXiv:2501.13192v2](https://arxiv.org/abs/2501.13192v2) (`Preprint, Feb 2026`; **full-text PDF verified, pp. 1–4**). Derives globally optimal symmetric threshold scheduling for Gauss-Markov MSE over i.i.d. erasure channels.
  2. *"Optimal stopping for Markov processes with positive jumps"* — [arXiv:2411.08796v1](https://arxiv.org/abs/2411.08796v1) (`Preprint, Nov 2024`; **abstract verified**). Classical mathematical stopping theory.
  3. Furnari & Farinella, *"Rolling-Unrolling LSTMs for Action Anticipation from First-Person Video"* (IEEE TPAMI 2020; classical precedent, **unverified full text here**). Anticipates actions without channel-timing constraints.
- **Overlap & Substantive Difference**: Classical remote estimation optimizes continuous MSE under known linear dynamics; action-anticipation models ignore wireless channel persistence. `R29-Cand-2` contrasts **equal stationary reliability (`0.50`) and equal current Good-state delivery (`0.70`)** differing only in Markov persistence ($0.90$ vs $0.10$), testing whether **predicted future semantic information gain** ($\mathbb{E}[a_{\rm later}]-a_{\rm now}$, matched on current confidence $a_{\rm now}$) governs the wait-vs-transmit reversal beyond channel-only opportunism.
- **Strongest Comparable Baseline**: Analytical 2-step stopping rule using calibrated current confidence + classical Markov channel forecast, plus always-early, always-late, and channel-state-only marginal-matched timing controls.
- **Ideal External Data**: Streaming sequential video/audio classification with natural monotonic evidence accumulation (`EPIC-KITCHENS-100`, `Something-Something-v2`, or sequential multi-frame/multi-utterance real streams split strictly by recording session/speaker).

### `R29-Cand-3` (`R29-C4` · L2 · Forward–Reverse Correlation Reversing Content Ordering & Implicit-ACK Feedback Semantics)
- **Closest Prior Works**:
  1. Soleymani, Assaad & Baras, *"Remote State Estimation over Unreliable Channels with Unreliable Feedback"* — [arXiv:2501.13192v2](https://arxiv.org/abs/2501.13192v2) (`Preprint, Feb 2026`; **full-text PDF verified**). Explicitly imposes **Assumption 2(i)** (p. 4): forward erasures $\gamma_t$ and backward erasures $\theta_s$ are strictly **mutually independent**, and backward messages carry only explicit channel ACK ($\gamma_k$ or erasure $H$).
  2. *"Capacity Region of Erasure Broadcast Channels with Common Message and Feedback"* — [arXiv:1910.05912v2](https://arxiv.org/abs/1910.05912v2) (`Published/Preprint 2019`; **abstract verified**). Asymptotic blocklength capacity with noiseless/independent feedback.
- **Overlap & Substantive Difference**: Directly breaks Assumption 2(i) of `2501.13192v2` by varying forward–reverse conditional survival $r = P(M=1\mid F=1) \in \{0.50, 0.90\}$ at identical directional erasure rates (`0.50, 0.50`). Shows that feedback arrival itself becomes an **implicit ACK**, freeing the finite feedback payload to carry private **receiver semantic intent** and simultaneously reversing optimal **forward content ordering** (`0.375` vs `0.300` exact finite-blocklength optimum).
- **Strongest Comparable Baseline**: Globally optimal static hybrid protocol (deferring common fact to reliable final slot — already attains `0.375` in Regime A!), constant-bit arrival-only feedback control (isolating arrival timing from bit payload), and explicit ACK/NACK + fixed priority.
- **Ideal External Data**: Real multi-field queryable documents (`CORD-v2` grouped by receipt template, or structured clinical/financial records where a common summary field and private query fields exist).

### `R29-Cand-4` (`R29-A1` · L1 · Confident Prior-Induced Substitutions vs Ambiguity under 12-Bit Sender Correction)
- **Closest Prior Works**:
  1. Shu et al., *"When Semantics Mislead Vision: Mitigating Large Multimodal Models Hallucinations in Scene Text Spotting and Understanding"* — [arXiv:2506.05551v2](https://arxiv.org/abs/2506.05551v2) (`Preprint, Oct 2025`; **full-text HTML verified**). Identifies "semantic hallucination" in MLLM scene-text reading (`TextHalu-Bench`) and proposes training-free receiver-side `ZoomText + Grounded Layer Correction`.
  2. Bautista & Atienza, *"Scene Text Recognition with Permuted Autoregressive Sequence Models (PARSeq)"* — ECCV 2022 (`arXiv:2207.06966`; classical precedent, **abstract/web verified**). Unifies context-free NAR and context-aware AR decoding inside one frozen backbone.
  3. *"HAT Super-Resolution and a PARSeq+CLIP4STR Voting Ensemble for Extreme In-the-Wild License Plate Recognition"* — [arXiv:2607.08896v1](https://arxiv.org/abs/2607.08896v1) (`Preprint, Jul 2026`; **abstract verified**). Uses confidence-weighted voting abstaining on uncertain positions.
- **Overlap & Substantive Difference**: Prior works operate purely on the receiver side (layer steering, SR, or abstaining on *low-confidence* characters). `R29-Cand-4` asks a sender-side communication question: under a strict **12-bit correction budget**, should a sender who sees HR ground truth repair the receiver's **most uncertain disagreement** (`H1`) or **most confidently wrong linguistic-prior substitution** (`H2`), verified via disabling only `PARSeq`'s cross-character context?
- **Strongest Comparable Baseline**: First-position high-confidence HR-vs-LR disagreement pointer, classical entropy-coded residual stream, and receiver-side confidence-calibrated context-free fallback.
- **Ideal External Data**: `TextZoom` (real paired LR/HR camera crops, grouped by original photograph) + OOV/alphanumeric license-plate or identifier crops (`TextHalu-Bench` / `SVT` / `IIIT5K` LR-HR pairs).

### `R29-Cand-5` (`R29-B2` · L1+L2 · Post-Outage Linguistic Self-Conditioning Persistence in Streaming Speech Receivers)
- **Closest Prior Works**:
  1. Aparin et al., *"Whisper Hallucination Detection and Mitigation via Hidden Representation Steering and Sparse AutoEncoders"* — [arXiv:2606.07473v1](https://arxiv.org/abs/2606.07473v1) (`Preprint, Jun 2026`; **full-text HTML verified**). Shows audio-encoder activations / `10–25` SAE latents separate non-speech Whisper hallucinations (`UrbanSound8K`, `WHAM!`).
  2. *"How to Reduce Whisper Hallucination"* — [arXiv:2609.32560v2](https://arxiv.org/abs/2609.32560v2) (`Preprint, Oct 2026`; **full-text HTML verified**). Demonstrates `whisper-large-v3` emits words on `61.9%` of pure room-tone silence clips and mitigates via negative-only distillation into weights.
  3. *"WhisperFlow: speech foundation models in real time"* — [arXiv:2412.11272v2](https://arxiv.org/abs/2412.11272v2) (`Preprint, Dec 2024`; **abstract verified**). Streaming Whisper adaptation.
- **Overlap & Substantive Difference**: Both 2026 papers target **pure non-speech silence hallucinations** via encoder activations or weight distillation; neither measures **causal persistence of a single mid-utterance outage hallucination into subsequently clean speech** nor separates **autoregressive text-decoder self-conditioning (`H1`)** from **acoustic encoder memory (`H2`)** by holding encoder states fixed and swapping length-matched fabricated decoder prefixes.
- **Strongest Comparable Baseline**: Zero-bit post-outage linguistic cache reset (clearing decoder history upon packet-loss indicator) and a matched-bitrate non-autoregressive CTC receiver (`wav2vec2-CTC` / `HuBERT-CTC`).
- **Ideal External Data**: `LibriSpeech` (speaker-disjoint fresh splits, forced word alignments; keeping all existing `R20/R21/R27` locked speakers sealed) or fresh `TED-LIUM` / `AMI` real conversational speech.

### `R29-Cand-6` (`R29-D2 + R29-A2` · L1 · Semantically Coupled Quantization Errors for Unknown Downstream Arithmetic)
- **Closest Prior Works**:
  1. Suresh et al., *"Correlated Quantization for Distributed Mean Estimation and Optimization"* — [arXiv:2203.04925v2](https://arxiv.org/abs/2203.04925v2) (`Published ICML 2022`; **abstract verified**). Proposes correlated randomized rounding across distributed workers for mean estimation.
  2. *"Correlated Quantization for Faster Nonconvex Distributed Optimization"* — [arXiv:2401.05518v1](https://arxiv.org/abs/2401.05518v1) (`Preprint, Jan 2024`; **full-text HTML verified**). Extends correlated quantization to `MARINA` via weighted AB-inequality for homogeneous distributed SGD gradients.
- **Overlap & Substantive Difference**: Prior correlated quantization assumes a **single known linear aggregate** (distributed mean/sum across nodes). `R29-Cand-6` asks whether a single-sender semantic encoder observing document tables (`FinQA`) or multi-sensor strides (`PhysioNet Gait`) can predict **unknown future sum-vs-difference operand couplings** before the query arrives, keeping marginal cell quantization distributions identical while switching rounding correlation sign.
- **Strongest Comparable Baseline**: Classical row-wise / paired sum-difference transform coding, delta coding, or exact scaled-integer entropy coding at identical total bit budget.
- **Ideal External Data**: `FinQA` (issuer-grouped financial tables with annotated arithmetic programs) and `PhysioNet Gait Database` (subject-grouped 16-sensor force signals).

### `R29-Cand-7` (`R29-D4` · L2 · Atomic Semantic Visibility vs Age-of-Information Freshness in Multi-Field Event Streams)
- **Closest Prior Works**:
  1. Maatouk et al., *"The Age of Incorrect Information: an Enabler of Semantics-Empowered Communication"* — [arXiv:2012.13214v3](https://arxiv.org/abs/2012.13214v3) (`Published IEEE/ACM ToN`; **abstract verified**). Penalizes duration of state mismatch.
  2. Zhang et al., *"Minimizing Quantized Semantic Age of Information (QSAoI) in Foundation Model-Based Semantic Communications"* — [arXiv:2606.31303v1](https://arxiv.org/abs/2606.31303v1) (`Preprint, Jun 2026`; **full-text HTML verified**). Co-designs mixed-precision quantization and FBL scheduling for single-state freshness + semantic accuracy.
  3. Bailis et al., *"Scalable Atomic Visibility with RAMP Transactions"* (SIGMOD 2014; classical database precedent, **cited directly**).
- **Overlap & Substantive Difference**: AoI/AoII/QSAoI treat state updates as atomic or additive per field without penalizing **cross-version phantom conjunctions** (combining field 1 from state $t$ with field 2 from state $t+1$ into a composite state that never occurred). `R29-Cand-7` tests whether withholding fresher single-field updates improves false-trigger risk at matched bitrate and marginal age.
- **Strongest Comparable Baseline**: Explicit `2–8` bit version counters / transaction IDs + deterministic snapshot buffering (classical RAMP metadata) and paired-field packet aggregation.
- **Ideal External Data**: `SentinelBench` scripted GUI monitoring timelines (application-held-out) or real multi-field transaction/telemetry streams with explicit conjunctive trigger rules.
