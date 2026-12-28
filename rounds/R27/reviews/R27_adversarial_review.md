# Round 27 — Hostile Cross-Model Double-Blind Adversarial Review (`R27-REV`)

- **Reviewer Role**: Hostile Cross-Model Double-Blind Reviewer (`R27-REV`, Antigravity isolated `research` subagent `29d4004b-3815-4617-b009-57f5007b0d5b`, strictly read-only, zero locked holdouts touched, zero R27 author/proposal files accessed)
- **Theme**: Cycle 7 · Round 27 — Refuting Common Intuitions & Finding Hard Counterexamples
- **Overall Adjudication**: **ADVANCE `1/7` (`Blind-4`: `31/40`, Hard Cap `<= 12.0` A800 GPU-min) · KILL `6/7` (`Blind-1, Blind-2, Blind-3, Blind-5, Blind-6, Blind-7`: `15–20/40`)**
- **Anti-Padding Discipline**: Only `Blind-4` clears the `>= 28/40` bar with a non-tautological, locally feasible, sharply falsifiable Layer-1+Layer-2 counterexample. None of the remaining six come close—several are directly contradicted by our own audited R20 data (`Blind-1`), mathematically tautological (`Blind-2`, `Blind-3`, `Blind-5`), already published + rate-invalid (`Blind-6`), or locally infeasible + underpowered (`Blind-7`). Zero padding enforced.

---

## 1. Executive 40-Point Scorecard (`Blind-1` through `Blind-7`)

| Candidate | Layer & Domain | Sci. Depth (`/10`) | Discrim. Power (`/10`) | Baseline Toughness (`/10`) | Feasibility & Hygiene (`/10`) | Total (`/40`) | Verdict | One-Line Kill / Advance Reason |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`Blind-4`** | **L1+L2 · Neural Speech (`EnCodec` + `Whisper`)** | **8** | **8** | **7** | **8** | **`31/40`** | **`ADVANCE` (Slot #1, `<= 12.0` GPU-min)** | Genuine non-tautological interleaving-inversion & free-packet-harm counterexample extending Law 21; clean `Arm N / W / M` `H1` vs `H2` isolation; both models locally cached; hardened with aperiodic Markov traces & latency-capped FEC. |
| `Blind-1` | L1 · Neural Speech (`EnCodec` RVQ Search) | 5 | 5 | 4 | 6 | `20/40` | **`KILL`** | **Directly undermined by audited R20 data** on the exact same frozen `EnCodec 24 kHz + Whisper-small.en` (`J4` *improves* WER `-1.26 pp` with `78.7%` flips; near-exact `E2` boosts SI-SDR `+0.388 dB`; `P2` gives null `8/16` WER `+0.40 pp`); `Wav2Vec2` not locally cached. |
| `Blind-3` | L1 · Document VLM (`Qwen2-VL`, `SROIE`) | 5 | 6 | 4 | 5 | `20/40` | **`KILL`** | **Oracle-spotlight tautology**: keeping the ground-truth total row sharp while blurring distractors makes the true answer the only legible number on the page (any imperfect clean-receipt extractor trivially drops when distractors are un-blurred); `sroie/` on disk is empty & zero local OCR packages installed. |
| `Blind-7` | L1 · Interactive Code Repair (`Qwen2.5-Coder-7B`) | 6 | 7 | 4 | 3 | `20/40` | **`KILL`** | No local `15.2 GB` `Qwen2.5-Coder-7B` or `EvalPlus`; severe statistical-power collapse (`~84%` pass@1 leaves very few genuine dual-family bugs); trivially killed by 1-line tool-side error-signature dedup using *fewer* tokens. |
| `Blind-2` | L1 · Multimodal VLM (`Qwen2-VL`, `CUB-200`) | 4 | 6 | 4 | 4 | `18/40` | **`KILL`** | **Bayes-optimal shrinkage tautology** (identical flaw killed in `R19-Blind-5`): any Bayes-optimal classifier given a truthful informative prior raises minority atypical-subgroup error while lowering overall error; preempted by `2612.25499v1`; `CUB-200-2011` missing locally & attribute-noisy. |
| `Blind-5` | L2 · Channel-Adaptive 1-Bit CSI (`EnCodec`) | 4 | 5 | 3 | 6 | `18/40` | **`KILL`** | **4-line Blackwell VoI tautology** rigged via a physically impossible $\rho=-1$ (`10/01`) anti-correlated regime; collapses on realistic Gilbert-Elliott fading; relies on unsupported `k=1` (`0.75 kbps`) EnCodec point; step backwards from R22 Law 22. |
| `Blind-6` | L1 · Vision Token Allocation (`MAE ViT-L/16`) | 4 | 6 | 2 | 3 | `15/40` | **`KILL`** | Known MAE random-vs-contiguous masking effect (He et al. 2022) + `2612.29796v1`; killed by 1-line `2×2` block-max AND **nuked by equal-bit accounting** (`301,448` bits = `37.7 KB` = `6.01 bpp` transmits the entire `224×224` image near-losslessly via JPEG!); neither model nor dataset cached. |

---

## 2. Ruthless Candidate-by-Candidate Critique

### `Blind-1` — Exact Minimum-MSE RVQ Search Degrades Frozen Neural Speech Recognition (`20/40` · **KILL**)
- **Empirical Self-Refutation from Audited R20 Data**: Audited `R20-C1` on the exact frozen `facebook/encodec_24khz` + `openai/whisper-small.en` pipeline (`16` `LibriSpeech dev-clean` speakers, `96` utterances, `37,688` frames) showed `J4` (`3.0 kbps`, `78.70%` tuple flips) reduced latent MSE `-9.574%`, lifted `SI-SDR` `+0.458 dB` (`16/16` speakers), and **improved** WER `-1.258 pp` (`95% CI [-2.339, -0.320] pp`); at `1.5 kbps` (`k=2`), `Arm E` lifted `SI-SDR` `+0.388 dB` and `Arm P2` gave null WER `+0.402 pp` (`95% CI [-1.351, +2.144] pp`, `8/16`). `Wav2Vec2-Large` not cached locally. **KILL.**

### `Blind-2` — Perfectly Truthful Semantic Side Information Increases Factual Attribute Errors (`18/40` · **KILL**)
- **Bayes-Optimal Shrinkage Tautology** (same flaw killed in `R19-Blind-5`): Any Bayes-optimal classifier with truthful informative prior $P(\text{typ}|S)=0.90$ raises minority atypical-subgroup error while strictly lowering overall error/NLL. Preempted by `2612.25499v1` / `2612.36839v1`; killed by 1-line calibrated late fusion; `CUB-200-2011` missing locally. **KILL.**

### `Blind-3` — Higher-Fidelity Receipt Restoration Increases Transaction-Total Errors Under Pixel-Identical Target Row (`20/40` · **KILL**)
- **Oracle-Spotlight Tautology**: Holding the ground-truth `TOTAL` row crisp while blurring distractors makes the ground-truth answer the only legible number on the page; any imperfect full-receipt extractor trivially drops when distractors are un-blurred (re-proving R19 Law 19). `external_datasets/sroie/` on disk is empty & zero local OCR packages installed. **KILL.**

### `Blind-4` — Bursty Enhancement Erasures Beat Evenly Dispersed Erasures on Frozen Neural Speech Codecs (`31/40` · **ADVANCE — Slot #1**)
- **Genuine Non-Tautological Dogma Refutation + Layer-2 Channel-Adaptive Decision Flip**: Attacks universal telecom interleaving dogma on frozen `EnCodec 24 kHz + Whisper-small.en` (`75 Hz`, `1.5 kbps` protected base `q=1..2` + `6` enhancement codebooks delivered at exact `p=1/3` -> `3.0 kbps` mean delivered payload). Extends Law 21 (`~30–40 ms` conv/LSTM transient spikes), cleanly isolates `H1` (EnCodec decoder transients) vs `H2` (Whisper Mel switching instability) via `Arm N / W / M`, and hardened against `8.33 Hz` periodic modulation (aperiodic 2-state Markov traces), constant `4-cb` / latency-matched `W=120 ms` MDS-FEC, and 1-line causal EMA smoothing / hysteresis gating. **ADVANCE (`31/40`, `<= 12.0` GPU-min).**

### `Blind-5` — Stale CSI With 50% Marginal Accuracy Beats Fresher CSI With 70% Marginal Accuracy (`18/40` · **KILL**)
- **4-Line Blackwell VoI Tautology + Impossible $\rho=-1$ (`10/01`) Rigging**: Collapses on realistic positive-correlation Gilbert-Elliott fading; relies on unsupported `k=1` (`0.75 kbps`) EnCodec point; strict step backwards from R22 Law 22. **KILL.**

### `Blind-6` — Top-Gradient Patch Transmission Loses to Uniform Random Patch Sampling on MAE/ViT (`15/40` · **KILL**)
- Known He et al. (2022) MAE random-vs-block masking effect + `2612.29796v1`; killed by 1-line `2×2` block-max AND `301,448` bits = `6.01 bpp` transmits the entire `224×224` image near-losslessly via JPEG; neither model nor dataset cached. **KILL.**

### `Blind-7` — More Truthful Failure Feedback Degrades Interactive LLM Code Repair (`20/40` · **KILL**)
- No local `Qwen2.5-Coder-7B` (`15.2 GB`) or `EvalPlus`; `~84%` pass@1 leaves severe low-power dual-family collapse; trivially killed by 1-line tool-side error-signature deduplication using *fewer* tokens. **KILL.**

---

## 3. Verbatim Hardened Experimental Contract for Authorized Pilot #1: `R27-P1` (`Blind-4`)

### A. Resource, Precision, and Firewall Envelope
- **Hard Resource Caps**: **`<= 12.0` A800 GPU-minutes (`720.0 s`)** total charged wall-clock GPU time (`S1..S5`), peak VRAM `<= 24.0 GiB`, immediate `KILL_STOP` on first failed gate.
- **Frozen Local Models**: `encodec_24khz` (FP32, TF32 off, `75 Hz`) + `whisper-small.en` (deterministic `temperature=0.0, num_beams=5, condition_on_previous_tokens=False`, official Whisper English normalizer).
- **Mandatory R26 Offline Pre-Split Firewall (`0/18` Locked Holdouts Touched)**:
  1. `FIT_CLEAN` (`8` unlocked `dev-clean` speakers) & `EVAL_CLEAN` (`16` unlocked `dev-clean` speakers), verified `0` overlap with `16` locked `dev-clean` confirmation speakers.
  2. Fresh external **`LibriSpeech dev-other`** (official OpenSLR-12): a **separate offline prep script** runs BEFORE the pilot script, verifies archive SHA-256 & `0` speaker overlap with all `dev-clean` / `train-clean-100`, deterministically hash-sorts `33` speakers, and physically extracts **ONLY** `FIT_OTHER` (`8` speakers × `6` utts = `48` utts) and `EVAL_OTHER` (`20` speakers × `6` utts = `120` utts), leaving `5` `RESERVED_DEV_OTHER` speakers physically **UNEXTRACTED** inside the archive! The pilot script NEVER opens `dev-other.tar.gz` or any reserved file.

### B. Exact Channel Mask & Stage Gates (`S1..S5`)
- **Periodic Exact-3-Phase Partition (`P-1, P-3, P-9, P-30`)**: `L_on` ON / `2 L_on` OFF across all 3 phases -> bit-exact `mean_3phases(m_t) == 1/3` on every frame.
- **Aperiodic 2-State Markov (`M-1.5, M-3, M-9, M-30`)**: Exact stationary $\pi_1 = 1/3$, $p_{10} = 1/L_{\text{on}}$, $p_{01} = 1/(2L_{\text{on}})$, `3` deterministic seeds/utt (zero periodic spectral line!).
- **`S1` (`<= 1.5` GPU-min)**: Offline manifest SHA-256 & `0/18` holdouts, exact `EnCodec` latent-sum parity (`max_abs_diff = 0.0`), mask `p=1/3` identities, clean & constant-rate anchors (`Clean, Base-2cb, Const-4cb, Const-8cb`) matching R20 within `<= 0.5 pp` and strictly monotonic `WER(8cb) < WER(4cb) < WER(2cb)`.
- **`S2` (`<= 3.5` GPU-min)**: Native Latent Switch (`Arm N`) on `P-1/3/9/30` & `M-1.5/3/9/30` (`EVAL_OTHER` primary `20` spk + `EVAL_CLEAN` `16` spk), speaker-clustered paired bootstrap (`10,000` resamples). **PASS** on `EVAL_OTHER` iff (i) $\Delta_{\text{per}} = \text{WER}(\text{P-3}) - \text{WER}(\text{P-30}) \ge +2.0\text{ pp}$ (`95% CI > 0`, `>= 14/20` spk) **AND** (ii) $\Delta_{\text{markov}} = \text{WER}(\text{M-1.5 or M-3}) - \text{WER}(\text{M-30}) \ge +1.5\text{ pp}$ (`95% CI > 0`, `>= 13/20` spk); else immediate **`KILL_STOP`**.
- **`S3` (`<= 2.5` GPU-min)**: Causal `H1` vs `H2` isolation (`Arm W` 5 ms Hann cross-faded dual-stream waveform vs `Arm M` dual-stream log-Mel switch) + `[0, 40 ms]` post-edge vs `[100, 300 ms]` steady-interior LSD/L2 overshoot (`95% CI > 0`).
- **`S4` (`<= 3.0` GPU-min)**: Lethal baselines fitted STRICTLY on `FIT_*`: `Base-Only (2cb, 1.5 kbps)` Free-Packet Harm test, `Oracle Const-4cb (3.0 kbps)`, `Causal W=9 frames (120 ms) Block MDS/FEC (equal 6.0 kbps tx)`, `1-Line Causal Latent EMA Smoother`, `Causal Zero-Lookahead Hysteresis Gating`.
- **`S5` (`<= 1.5` GPU-min)**: Cross-cohort consistency (`EVAL_CLEAN` + `EVAL_OTHER`), max-length repetition-loop check, self-replay from raw full-precision IEEE-754 float64 `per_utterance_raw.jsonl` to `<= 1e-12`.
