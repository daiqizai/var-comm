# Round 27 — Anonymized Blind Dossier (`Blind-1` through `Blind-7`)

All origin labels, author tags, and initial rankings have been stripped. Each candidate proposes a falsifiable dogma-refutation counterexample for Cycle 7 · Round 27.

---

## `Blind-1` — Exact Minimum-MSE RVQ Search Degrades Frozen Neural Speech Recognition (Layer 1 · Neural Speech)
- **Dogma & Counterexample**: Given frozen pretrained RVQ codebooks (`EnCodec 24 kHz`, `1.5 kbps` = 2×1024 codebooks at 75 frames/s), replacing native sequential greedy RVQ (Sender A) with exact joint exhaustive search over all $1024 \times 1024$ codeword pairs minimizing squared latent distortion $\|z - e_i - e_j\|_2^2$ (Sender B) mathematically guarantees strictly $\le$ latent MSE on **every frame** at **zero extra bits**, yet is predicted to **increase** downstream ASR WER (frozen EnCodec decoder -> frozen `Wav2Vec2` / `Whisper`) on real speech.
- **H1 vs H2**: `H1` (Learned greedy codeword compatibility): decoder adapted to sequential RVQ pair distribution; joint search picks rare off-manifold pairs $(i,j)$ that lower latent $L_2$ yet trigger acoustic artifacts. `H2` (Temporal residual jitter): framewise independent global optima jump discontinuously across frames, corrupting phonetic transitions.
- **Discriminating Intervention**: Match aggregate latent MSE across (i) joint search + conditional-pair surprisal penalty $-\lambda \log \hat p(j\mid i)$ (tests `H1`) vs (ii) joint search + temporal residual-continuity penalty $\mu \|\Delta r_t\|^2$ (tests `H2`); verify transfer across two independent ASR models (`Whisper` & `Wav2Vec2`).
- **Cheapest Lethal Baseline**: Simple validation-tuned prior penalty $J(i,j)=\|z-e_i-e_j\|^2-\lambda\log \hat p(j\mid i)$, or finding that joint RVQ actually *improves* or leaves WER unchanged!
- **Literature Context**: `arXiv:2402.01271v1` (full text verified) showed *end-to-end jointly trained* Beam-search RVQ improved ViSQOL `3.81->4.02` at 6 kbps; did NOT test inference-time exact joint RVQ on a frozen greedy-trained codec for downstream ASR.
- **Data & Metric**: Independent speakers (`LibriSpeech`/`LibriTTS` clean + other, speaker-clustered bootstrap), WER/CER, latent MSE, PESQ/STOI/Mel-L1, conditional surprisal.

---

## `Blind-2` — Perfectly Truthful Semantic Side Information Increases Factual Attribute Errors (Layer 1 · Multimodal VLM)
- **Dogma & Counterexample**: Transmitting a **100% verified truthful** coarse semantic tag (e.g., exact bird species / object subtype) alongside a rate-limited compressed image improves recognition of typical attributes on a frozen VLM (`Qwen2-VL`), yet is predicted to **increase factual attribute errors** on atypical individuals (e.g., uncommon plumage color) by $\ge 5$ pp at intermediate bitrates where visual cues contradict species stereotypes.
- **H1 vs H2**: `H1` (Semantic substitution): receiver overwrites weak visual evidence with species-level linguistic stereotype. `H2` (Modality competition): extra text tokens dilute visual attention regardless of semantic content.
- **Discriminating Intervention**: Matched visual observation & token length across 4 prompts: (i) no side info, (ii) true natural-language species name, (iii) length-matched opaque ID, (iv) opaque ID + few-shot demonstrations establishing *typical* vs *reversed* attribute associations. `H1` predicts errors track the experimentally reversed association; `H2` predicts load-dependent drop independent of association polarity.
- **Cheapest Lethal Baseline**: Calibrated late-fusion combining visual-only posterior and species-conditioned prior $P(\text{attr}\mid \text{species})$, plus validation-tuned modality weighting.
- **Literature Context**: `arXiv:2612.25499v1` (full text verified, Dec 2026) probed pathology VLMs under Gaussian blur and showed text-only errors recur when visual detail degrades; `2612.36839v1` studied geographic priors in remote sensing. `Blind-2` targets explicitly transmitted truthful side-info packets + opaque-ID association reversal on fine-grained attributes (`CUB-200-2011`).
- **Data & Metric**: `CUB-200-2011` (or fine-grained attributed visual dataset), independent deduplicated photographs (species-clustered CIs), atypical-subgroup error jump alongside typical-subgroup gain.

---

## `Blind-3` — Higher-Fidelity Receipt Restoration Increases Transaction-Total Errors Under Pixel-Identical Target Row (Layer 1 · Document Vision)
- **Dogma & Counterexample**: Improving global reconstruction fidelity (PSNR, LPIPS, overall OCR CER) on a receipt monotonically reduces downstream factual extraction errors. Predicted counterexample: restoring non-target receipt areas while holding the **entire true-total row pixel-identical** makes competing printed amounts (subtotal, tax, cash tendered) legible and causes a frozen VLM (`Qwen2-VL`) to extract the **wrong** transaction total ($\ge 3$ pp drop despite higher PSNR/LPIPS/OCR!).
- **H1 vs H2**: `H1` (Semantic distractor activation): newly legible competing monetary amounts hijack field selection. `H2` (Local damage): global restoration silently corrupts target digits.
- **Discriminating Intervention**: Hold the entire true-total row pixel-identical while independently restoring (a) competing monetary fields, (b) matched-length non-monetary text, (c) matched-PSNR background regions; swap competing monetary values across receipts to test whether errors track the swapped distractor numbers.
- **Cheapest Lethal Baseline**: OCR + deterministic field-selection rule, target-crop extraction, or MSE-trained restoration; kill if locking target row removes error jump or if errors are not drawn from other printed monetary amounts.
- **Literature Context**: `arXiv:2612.24622v1` (full text verified, Dec 2026) found higher visual resolution (`256->828` tokens) *improved* document reading by `+8.6` pts and suppressed parametric memory overrides — opposite direction to `Blind-3`.
- **Data & Metric**: `SROIE` receipts (independent original receipts), exact integer-cent total accuracy, fraction of errors matching another printed monetary value on the same receipt.

---

## `Blind-4` — Bursty Enhancement Erasures Beat Evenly Dispersed Erasures on Frozen Neural Speech Codecs (Layer 1+2 · Neural Speech Channel-Adaptive)
- **Dogma & Counterexample**: At equal average packet loss rate, interleaving/dispersing erasures always beats bursty erasures. Counterexample on frozen `EnCodec 24 kHz` + frozen `Whisper-small.en`: protect 2 base RVQ codebooks continuously (`1.5 kbps`) and transmit 6 enhancement codebooks over an erasure link delivering exactly `p = 1/3` of enhancement packets (identical **`3.0 kbps`** mean delivered payload). Compare **Dispersed (`40 ms` on / `80 ms` off)** vs **Intermediate (`120/240 ms`)** vs **Bursty (`400/800 ms`)**, phase-averaged over random shifts. Prediction: Bursty/Intermediate achieves strictly lower WER than Dispersed despite 10× longer contiguous low-rate intervals!
- **4-Part Channel-Adaptive Contract**: Receiver observes exact enhancement packet arrival mask (`1/0` per frame) -> causality satisfied; under identical average erasure rate `p = 1/3`, burstiness flips optimal interleaving/scheduling & concealment decisions (interleaving *harms* instead of helps!).
- **H1 vs H2**: `H1` (Neural decoder transients): frequent quantizer-depth switching excites convolutional/LSTM synthesis transients across frame boundaries. `H2` (ASR acoustic instability): rapid timbral/quality alternation disrupts Whisper's Mel encoder even without decoder transients.
- **Discriminating Intervention**: Compare (i) native time-varying EnCodec latent switching vs (ii) offline diagnostic decoding continuous 8-codebook and continuous 2-codebook streams separately and switching their aligned **log-Mel spectrograms** under identical masks (isolates `H1` vs `H2` cleanly!).
- **Cheapest Lethal Baseline**: Transmit a **constant 4-codebook (`3.0 kbps`)** stream (no switching!), plus phase-averaged burst-length sweep and simple cross-fading / smoothed latent gating at transitions.
- **Literature Context**: `arXiv:2406.08900v1` (full text verified, Jun 2024) trained PLC/FEC for NESC under 120/320/1000 ms bursts with POLQA/ViSQOL, without testing equal-payload bursty-vs-dispersed WER inversion on frozen `EnCodec + Whisper`.
- **Data & Metric**: Independent speakers (`LibriSpeech` clean + other, speaker-clustered paired CIs), normalized WER (substitutions/deletions/insertions separately), Mel-Cepstral / transient boundary energy.

---

## `Blind-5` — Stale CSI With 50% Marginal Accuracy Beats Fresher CSI With 70% Marginal Accuracy at Equal 1-Bit Feedback (Layer 2 · Channel-Adaptive Feedback)
- **Dogma & Counterexample**: Given an equal 1-bit feedback budget, the channel report with higher next-packet prediction accuracy necessarily yields better downstream AI performance. Counterexample on 2-packet `EnCodec` RVQ transmission (`1` layer `35.44%` WER, `2` layers `16.53%`, outage `100%`; choice between repeating Layer 1 vs sending Layers 1+2): **Older 1-bit report $S$** reveals common-outcome (`11/00` w.p. 0.5/0.5) vs split-outcome (`10/01` w.p. 0.5/0.5) regime (`50%` individual packet prediction accuracy!), whereas **Fresher 1-bit report $F$** predicts the common outcome with `90%` accuracy in regime 1 and is uninformative in regime 2 (`70%` marginal accuracy!). Exact calculation: $S$ achieves `46.85%` expected WER vs `51.58%` for $F$ and No-Feedback (`4.73` WER point win for the *less accurate* marginal predictor!) because the decision rule depends on $18.91 P(11|z) > 64.56 P(01|z)$.
- **4-Part Contract**: Sender observes 1-bit causal report ($S$ at $t-2$ or $F$ at $t-1$) before committing both packets at $t$; flips between Repetition `(L1, L1)` vs Progressive `(L1, L2)`; wrong-decision cost `9.46` / `32.28` WER pts conditionally.
- **H1 vs H2**: `H1` (Task-relevant joint-event CSI): AI decisions depend on joint delivery structure rather than marginal reliability accuracy. `H2` (Controller miscalibration): fresher report loses due to miscalibrated mapping.
- **Discriminating Intervention**: Compute exact Bayes-optimal action from true conditional mask PMFs for both $S$ and $F$, sweep fresh-report accuracy vs regime separability, shuffle $S$ preserving $F$ & masks, and add 2-bit `(S,F)` upper bound.
- **Cheapest Lethal Baseline**: 4-entry lookup table, equal-byte `(2,1)` RS/MDS & repetition, deadline-matched interleaving, AND testing whether the phenomenon survives under **realistic Markov / Gilbert-Elliott / real wireless channel traces** rather than an engineered 2-regime toy!
- **Literature Context**: `arXiv:2609.18368v2` (abstract, Sep 2026) studies semantic CSI feedback for MIMO beam selection, not equal-bit feedback ranking reversal between marginal accuracy and source-side RVQ depth adaptation.
- **Data & Metric**: `LibriSpeech` clean + other (speaker-clustered), corpus WER & conditional regret.

---

## `Blind-6` — Top-Gradient Patch Transmission Loses to Uniform Random Patch Sampling on Pretrained MAE/ViT (Layer 1 · Vision Token Allocation)
- **Dogma & Counterexample**: Under strict packet budgets (`49/196` visible `16×16` patches = `301,448` bits/image incl. 8-bit position headers on frozen `MAE ViT-L/16`), transmitting the top-49 patches by clean-image task-gradient magnitude loses in species classification accuracy to **uniform random** 49-patch transmission despite retaining far more gradient mass.
- **H1 vs H2**: `H1` (Redundant semantic evidence): top gradients cluster onto one bird part, discarding complementary parts. `H2` (Mask-distribution mismatch): MAE was pretrained on uniform random masks, so spatially contiguous deterministic masks hurt its encoder regardless of content.
- **Discriminating Intervention**: Cross (i) gradient-ranked vs random patches **matched for spatial occupancy & pairwise distance histogram** with (ii) classification heads trained under random masks vs mixed random+gradient masks; compare greedy submodular/recomputed marginal sensitivity.
- **Cheapest Lethal Baseline**: Spatial NMS before top-49 selection, or selecting 1 highest-gradient patch per `2×2` block (stratified local max).
- **Literature Context**: `arXiv:2612.29796v1` (abstract, Dec 2026, *Ansight*) studies spatially diverse answer-sensitive visual token pruning; `Blind-6` explicitly tests the `H1` vs `H2` causal mechanism on annotated anatomical parts (`CUB-200-2011`).
- **Data & Metric**: `CUB-200-2011` (independent images, species-clustered sensitivity), macro top-1 accuracy, distinct visible anatomical part coverage.

---

## `Blind-7` — More Truthful Failure Feedback Degrades Interactive LLM Code Repair (Layer 1 · Interactive Code Agents)
- **Dogma & Counterexample**: Returning additional verified failing test cases over a reliable tool channel always helps an LLM agent repair buggy code. Counterexample on frozen `Qwen2.5-Coder-7B-Instruct` over `HumanEval+`/`MBPP+`: for initial buggy solutions failing two distinct failure families `A` and `B`, compare 1-round repair given Minimal `(A1, B1)` vs Expanded Balanced `(A1, B1, A2, B2)` vs Expanded Skewed `(A1, B1, A2, A3)` (all original evidence kept visible, no truncation). Prediction: Expanded Skewed improves family `A` yet **reduces complete held-out `pass@1` below Minimal `(A1, B1)`**!
- **H1 vs H2**: `H1` (Implicit frequency weighting): agent interprets higher failure multiplicity as priority and sacrifices minority family `B`. `H2` (Context interference): extra diagnostic tokens hurt reasoning regardless of family balance.
- **Discriminating Intervention**: Match token lengths & randomize order across balanced vs skewed packets, then **reverse the skew (`A <-> B`)** — `H1` predicts the neglected failure family flips symmetrically; `H2` predicts symmetric length-only drop.
- **Cheapest Lethal Baseline**: Return 1 representative failure per family + explicit count (`A1 [3 failures], B1 [1 failure]`) vs exact repetition vs distinct failures; kill if order/length matching eliminates degradation.
- **Literature Context**: `arXiv:2504.06939v2` (abstract, Apr 2025, *FeedbackEval*) benchmarks feedback-driven LLM code repair across feedback types, without a length-matched skew-reversal causal test of truthful-multiplicity harm.
- **Data & Metric**: `EvalPlus HumanEval+ / MBPP+` (partitioned into diagnostic vs untouched evaluation test pools; independent unit = programming problem), complete held-out `pass@1`, minority-family repair rate, regression rate.
