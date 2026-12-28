# Round 2 — Pre-Registered Phase 4 Mechanism Experiment Plan

- **Date:** 2026-12-27
- **Basis:** Blind adversarial review (`rounds/R2/reviews/R2_adversarial_review.md`, `task-392`) selected 4 of 7 shortlisted candidates (`R2-Cand-3`, `R2-Cand-1`, `R2-Cand-4`, `R2-Cand-5`), killing `R2-Cand-6` and deferring `R2-Cand-2` & `R2-Cand-7`.
- **Continuation Budget Compliance:** Exactly 1 of 4 slots (`R2-P1`) continues R1 (`R1-P1`); 3 of 4 slots (`R2-P2`, `R2-P3`, `R2-P4`) are brand-new cross-domain mechanisms across speech (`FSDD`), conditional diffusion/sequential execution (`SD1.5`), and scanned document visual-semantic repair (`FUNSD` + `DINOv2-wReg-B`).
- **Locked Clean Holdouts (STRICTLY UNTOUCHED in Phase 4):**
  - `CORD-V2-TEST100` (`cord_v2/test_structured.json`)
  - `FUNSD-TE50` (`funsd/test.parquet`)
  - `FSDD-HOLD-2SPK` (`fsdd/fsdd_holdout_2spk_manifest.json` — speakers `theo`, `yweweler`)
  - `R2-P3 confirm_seeds 10000..10199`
- **Hardware Assignment (checked via `nvidia-smi`):**
  - `R2-P1`: CPU (`CUDA_VISIBLE_DEVICES=""`), budget 0 GPU-min, max 20 wall-min.
  - `R2-P2`: CPU (`CUDA_VISIBLE_DEVICES=""`), budget 0 GPU-min, max 20 wall-min.
  - `R2-P3`: GPU 1 (`CUDA_VISIBLE_DEVICES=1`, 0% util, 60.5 GiB free), budget ≤20 GPU-min.
  - `R2-P4`: GPU 3 (`CUDA_VISIBLE_DEVICES=3`, 0% util, 60.5 GiB free), budget ≤20 GPU-min.
- **Universal Reproducibility & Audit Contract (All 4 Experiments):**
  1. Small-batch sanity check (`sanity_check.json`) verifying zero label/ground-truth leakage into encoder/conditioner, exact baseline reproduction, and CSV-to-summary recomputation parity.
  2. Exact total resource accounting: forward bits, feedback bits, reliability/index/seed metadata bits, compute evaluations, wall-clock latency, and GPU memory.
  3. Per-independent-unit CSV (`per_unit_results.csv`) + `summary.json` with 2,000-resample paired bootstrap 95% CIs computed strictly at the **independent source unit** level (document, speaker/utterance-grouped, or episode).
  4. Optional guarded `--mode confirm` code path that refuses to run unless explicitly invoked in Phase 5 after locking!

---

## `R2-P1` (`R2-Cand-3` / `R2-D Q1`) — Capacity- & MI-Matched Hard-Erasure vs Soft-Evidence Interface Phase Transition
- **Layer:** L1 + L2 (Sole R1-P1 continuation)
- **Output Dir:** `experiments/R2-P1_interface_phase/`
- **Core Hypothesis:** Even when matching **source-specific mutual information** $I(F;Z)$ (not merely symmetric channel capacity $C$) and allowing **optimized short-block joint source-channel encoders + optimal joint-TV-constrained randomized decoders**, Hard-Erasure vs Soft-Evidence interfaces exhibit a genuine dual phase reversal governed by factual prevalence $p$ and perceptual tolerance $\delta$, and this reversal persists on empirical correlated multi-attribute distributions from `CORD-V2-VAL100` and `FUNSD-TR149`.
- **Visible Information & Fair Accounting:** Transmitter & receiver know shared context/prior $P(F)$ and channel law before coding. Reliability flag on soft channel is explicitly accounted for in two modes: (a) **free CSI** (channel-provided LLR/state) AND (b) **charged reliability-tag** (charging $B_{\mathrm{tag}}$ bits/block out of the rate budget or comparing against a BEC with extra bits).
- **Mandatory Baselines & Interventions:**
  1. Exact 1-symbol corrected analytical + LP verification (`p=0.02..0.50`, `delta=0..0.15`), matching BOTH symmetric capacity $C=0.55188$ AND source-specific $I(F;Z)$ (`p*=0.039802`, `delta*=0.089448`).
  2. Exact 2-symbol (`n=2`, all 256 deterministic encoders reduced by symmetry + exact LP optimal joint-TV-constrained stochastic decoder) AND 4-symbol (`n=4`, structured/block-code & optimized JSCC encoder search incl. repetition, parity, Hamming/MDS, non-injective mappings + exact LP joint-TV decoder) under:
     - Equal symmetric capacity $C$,
     - **Equal actual block mutual information $I(F^n; Z^n)$** (directly testing the reviewer's lethal finding on non-injective encoders!),
     - Varying pairwise correlation $\rho \in \{0, 0.3, 0.6\}$ between binary facts!
  3. Real empirical multi-attribute distributions extracted strictly from **`CORD-V2-VAL100`** (receipt binary attributes: e.g. `has_tax`, `has_discount`, `has_change`, `has_sub_total`, conditioned on menu item count strata) and **`FUNSD-TR149`** (form binary attributes: e.g. `has_header`, `has_other`, `dense_questions`, `long_answers`), with 2,000-resample **document-level paired bootstrap** (resampling documents to estimate uncertainty over empirical joint distributions!).
- **Pre-Registered Pass Gates (ALL must hold):**
  1. Reproduce corrected 1-symbol analytical formulas to `< 1e-6` (`delta*=0.072330` capacity-matched, `0.089448` MI-matched; `p*=0.104507` capacity-matched, `0.039802` MI-matched).
  2. Under **source-MI matching** (`I_H = I_S`), both sign reversals survive with `>= 0.25 pp` absolute separation at pre-registered operating points.
  3. Under **optimized `n=2` and `n=4` block coding** with **joint TV realism**, a non-empty dual reversal region survives BOTH equal-capacity AND equal-actual-block-MI matching (or explicitly maps the exact boundary where block coding kills it!).
  4. On at least one real empirical multi-attribute distribution (`CORD-V2-VAL100` or `FUNSD-TR149`), the optimized Hard vs Soft joint-realism frontier exhibits a statistically verified crossover (95% document-bootstrap CI of `D_H - D_S` strictly `< 0` at one operating point and strictly `> 0` at another) under both capacity matching and actual-MI matching.
- **Kill Conditions:** Reversal vanishes everywhere under actual block-MI matching for optimized `n=2,4` coding, OR fails to appear on real empirical multi-attribute distributions, OR disappears once soft CSI/tag overhead is charged.

---

## `R2-P2` (`R2-Cand-1` / `R2-C Q2`) — Confusion-Aware Set-Valued Semantic Fragmentation (`AAB` vs `MDS`) on Real Speech (`FSDD`)
- **Layer:** L1 + L2
- **Output Dir:** `experiments/R2-P2_setvalued_codebook/`
- **Core Hypothesis:** On real degraded human speech (`FSDD-DEV-4SPK`, 10 spoken digits, 4 dev speakers via strict leave-one-speaker-out CV), the receiver's natural acoustic confusion geometry causes a channel-adaptive semantic codebook to beat equal-bit optimized `[3,2]` `GF(4)` MDS AND conventional UEP in Regime I (1-of-3 / 2-of-3 erasures, 50% mean arrival), while optimized `[3,2]` MDS beats the Regime-I code in Regime II (0-of-3 / 2-of-3 erasures, same 50% mean arrival) — and destroying confusion geometry via training-only label permutation removes `>= 70%` of the gain.
- **Data & Strict Holdout Isolation:**
  - **ONLY** read `fsdd_dev_4spk_manifest.json` (`george`, `jackson`, `lucas`, `nicolas`, 2,000 wavs). **NEVER** read `theo` or `yweweler` in Phase 4!
  - Use **4-fold Leave-One-Speaker-Out (LOSO)** cross-validation: in each fold, train a clean lightweight acoustic classifier (log-mel + MFCC + delta features + regularized MLP/logistic/SVM) on 3 speakers (clean AND degraded receiver views: realistic band-limiting + additive babble/pink noise + short temporal occlusion), calibrate receiver confusion geometry + optimize all codebooks strictly on the 3 training speakers (or nested inner split), and evaluate ONLY on the held-out 4th speaker!
- **Packet & Bit Alignment (Exact 3 packets × 2 bits = 6 forward bits, zero feedback):**
  - 10 digit classes (`0..9`), 3 packets each carrying a 2-bit symbol in `GF(4) = {0,1,2,3}` (6 total forward bits per utterance; zero feedback!).
  - Note: Any 2 packets carry `4 bits` (`16 >= 10` states), so a `[3,2]` `GF(4)` MDS code (any 2 of 3 packets uniquely recover all 10 digits with ZERO ambiguity!) fits naturally on 10 classes!
  - Compare strictly at **exact 3 × 2-bit = 6 forward bits** under exact mask averaging for Regime I (`P(|M|=1)=0.5, P(|M|=2)=0.5`, mean arrival `0.50`) and Regime II (`P(|M|=0)=0.25, P(|M|=2)=0.75`, mean arrival `0.50`):
    1. **Optimized `[3,2]` `GF(4)` MDS** (optimizing the bijective assignment of 10 digits into the 16 `GF(4)^2` codewords to minimize Regime-I 1-packet collision!).
    2. **Conventional UEP / Repetition baseline** (3 packets = e.g. `(c1, c1, c2)` duplicating a fixed class-frequency/entropy-optimal 2-bit coarse partition + 1 refinement bit-pair without pairwise confusion geometry, PLUS pure repetition `(c1, c1, c1)`).
    3. **Confusion-Aware Semantic Codebook** (optimizing the 3 × 2-bit fragment mappings directly for empirical receiver confusion-set ambiguity + expected conformal prediction-set size on training speakers, via coordinate ascent / simulated annealing + exact discrete search).
    4. **Unrestricted Optimal Codebook** (high-restart global combinatorial search over all $4^{10 \times 3}$ fragment assignments on training speakers — the reviewer's lethal baseline!).
    5. **Negative Control (Training-Only Geometry Permutation):** Randomly permute digit labels when fitting the confusion matrix on training speakers while keeping true test geometry fixed!
  - Evaluate BOTH: (a) **Pairwise/candidate-set ambiguity rate** (using actual receiver top-$k$ / thresholded candidate sets AND full calibrated posterior conformal prediction sets at $\alpha \in \{0.05, 0.10\}$!), AND (b) **Expected Conformal Prediction-Set Size $\mathbb{E}|C|$ at matched realized coverage $\ge 1-\alpha$** (split/cross-conformal calibration on held-out calibration utterances, ensuring zero coverage cheating!).
  - Test BOTH genie-clean sender label $Y$ AND **realistic imperfect frozen sender classifier $\hat Y_{\text{tx}}$** (explicitly measuring source-error degradation!).
- **Pre-Registered Pass Gates (ALL must hold across 4 LOSO dev speakers):**
  1. Toy 4-class exact witness sanity check matches `11.00%` / `16.67%` / `25.00%` / `29.00%` to `< 1e-9`.
  2. In Regime I on real FSDD degraded speech: Confusion-aware codebook reduces ambiguity by **`>= 3.0 pp`** absolute vs optimized `[3,2]` MDS AND **`>= 2.0 pp`** vs optimized conventional UEP.
  3. In Regime II (same 50% mean arrival): Optimized `[3,2]` MDS beats the Regime-I confusion-aware codebook by **`>= 1.5 pp`** absolute (genuine two-way phase reversal!).
  4. Training-only geometry permutation removes **`>= 70%`** of the Regime-I gain over MDS.
  5. Reversal holds on **at least 3 of 4 dev LOSO speakers** (setting up ≥4/6 including untouched Phase-5 confirmation speakers!), survives matched-coverage conformal prediction-set size evaluation, and remains positive with an imperfect clean-side sender classifier.
- **Kill Conditions:** Conventional UEP within `0.5 pp` throughout, gain survives geometry permutation, reversal disappears after matched-coverage conformal calibration, or sender prediction errors erase the advantage.

---

## `R2-P3` (`R2-Cand-4` / `R2-A Q1`) — Speculative Execution Trees under Channel Delay (with Real A800 GPU Batching & Late-Arrival Correction)
- **Layer:** L2
- **Output Dir:** `experiments/R2-P3_speculative_trees/`
- **GPU Assignment:** `CUDA_VISIBLE_DEVICES=1` (A800-80GB, 0% util, 60.5 GiB free).
- **Core Hypothesis:** Under a fixed deadline and identical action uncertainty, changing the predicted channel arrival-time distribution **reverses** optimal speculative tree topology (wide-shallow in early regime vs narrow-deep in late regime), AND this reversal survives (a) optimal anytime static execution ordering, (b) single-path speculation + shared action-independent precomputation + late-arrival state correction (the lethal `2612.38546v1`-style baseline!), (c) continuous task fidelity (not only all-or-nothing binary deadline completion!), and (d) **real measured A800 GPU batching wall-clock latency** (`batch_size = 1, 2, 4`) on frozen `SD1.5 fp16` conditional multi-step denoising trajectories!
- **Experimental Design (2 Linked Real Probes, Zero Overclaiming):**
  - **Probe A — Real Frozen `SD1.5 fp16` Conditional Multi-Step Denoising on A800 (`CUDA_VISIBLE_DEVICES=1`)**:
    - Explicitly framed as *delayed-action conditional sequential generative inference* (respecting reviewer warning: do NOT label prompt-conditioned SD1.5 as physical robot world-model control!).
    - Use `N = 64` real initial scene contexts from `FUNSD-TR149` / deterministic latent seeds (`dev_seeds 0..63`, keeping `confirm_seeds 10000..10063` untouched!), each paired with 4 distinct semantic editing/continuation actions $A \in \{0,1,2,3\}$ (with known non-trivial prior, e.g., uniform or skewed $(0.40, 0.25, 0.20, 0.15)$) requiring $L$ sequential DDIM denoising steps (e.g., $L=6$ or $L=8$ sequential UNet evaluations from $t=T\to 0$).
    - Measure **actual A800 wall-clock latency** (`torch.cuda.synchronize()`) per UNet forward step for batch sizes $B \in \{1, 2, 4\}$ (so parallel batching is NEVER assumed to cost $B\times$ linearly — we measure true wall-clock cost $c(B)$!).
    - Implement ALL mandatory baselines on identical cached initial latents, actions, and delay draws:
      1. **Wait-and-generate** (starts only upon arrival; zero wasted compute, hits deadline crunch).
      2. **Wide-shallow speculative tree** (prioritize breadth across actions before deepening).
      3. **Narrow-deep speculative tree** (prioritize depth on top actions before widening).
      4. **Best Fixed Anytime Static Schedule** (DP-optimal static execution order that continues deepening if packet hasn't arrived yet — explicitly separating delay-forecast value from observing non-arrival!).
      5. **Delay-Forecast Adaptive DP Tree** (uses realistic imperfect delay-regime forecast with accuracy $q_{\text{fc}} \in \{0.75, 0.85, 1.0\}$ — NO oracle future arrival time!).
      6. **LETHAL BASELINE — Single-Path Speculation + Action-Independent Precomputation + Late-Arrival State Correction** (runs 1 speculative trajectory before arrival, caches shared text/VAE/unconditional precomputation, and upon action arrival switches conditioning mid-trajectory via SDEdit-style partial re-noising / latent continuation from step $t_{\text{arr}}$ using remaining wall-clock budget, directly emulating `2612.38546v1`!).
    - Evaluate BOTH **binary deadline completion** AND **continuous task fidelity** (negative L2 latent distance + LPIPS/CLIP-or-DINOv2 cosine similarity to the authoritative full-$L$-step reference image conditioned on the true action $A$, normalized to `[0,1]` task utility!).
  - **Probe B — Exact DP Schedule & Batch-Cost Phase Diagram (Sweep over Batch Speedup $c(B)/c(1)$ and Delay Forecast Accuracy)**:
    - Maps the exact boundary of GPU batching efficiency $c(B)/c(1)$ and state-correction fidelity $\eta_{\text{corr}}$ where wide-vs-deep reversal exists vs collapses into batching-free parallelism or single-path correction!
- **Pre-Registered Pass Gates (ALL must hold):**
  1. Reproduce toy 4-action analytical table (`100%/25%` vs `75%/50%`, crossover $p=0.5$) to `< 1e-9`.
  2. Wide beats Deep by **`>= 5.0 pp`** in Early regime; Deep beats Wide by **`>= 5.0 pp`** in Late regime (both in completion AND continuous normalized fidelity!).
  3. Delay-informed DP tree (with realistic forecast accuracy $\le 0.85$, NO realized-arrival cheating) beats **Best Fixed Anytime Static Policy** by **`>= 5.0 pp`** AND beats **Single-Path + Action-Independent Precomp + Late-Arrival Correction** by **`>= 3.0 pp`** on continuous task utility (`95%` episode-bootstrap CI strictly `> 0`).
  4. The reversal **survives real measured A800 GPU batching wall-clock timing** (`B=1,2,4`).
- **Kill Conditions:** Real A800 GPU batching makes $B=4$ nearly free so batching eliminates the wide-vs-deep tradeoff; OR single-path late-arrival correction comes within `1.0 pp` throughout; OR reversal exists only under all-or-nothing binary deadline completion and vanishes under continuous task fidelity.

---

## `R2-P4` (`R2-Cand-5` / `R2-D Q2`) — Streaming Inner-Product Sketches & Adaptive Generator Overfitting on Real Forms (`FUNSD` + `DINOv2`)
- **Layer:** L1 + L2
- **Output Dir:** `experiments/R2-P4_sketch_overfit/`
- **GPU Assignment:** `CUDA_VISIBLE_DEVICES=3` (A800-80GB, 0% util, 60.5 GiB free).
- **Core Hypothesis:** When a receiver repairs erased regions of real scanned forms (`FUNSD-TR149`) by selecting among $K \in \{1, 4, 16, 64, 256\}$ diverse real candidate repairs using a fixed-rate quantized randomized inner-product sketch of frozen `DINOv2-wReg-B` features, **oracle best-candidate distortion improves with $K$ while naive sketch-selected distortion degrades and false acceptance rises sharply** (winner's curse / sketch overfitting). Multiplicity-aware thresholding or split-sketch validation recovers `>= 50%` of the degradation at fixed bits — AND we critically test whether corrected sketches can beat the **lethal equal-bit direct PCA/VQ feature transmission baseline** at any rate!
- **Data & Strict Holdout Isolation:**
  - **ONLY** use `FUNSD-TR149` (`train.parquet`, 149 forms). **NEVER** open `FUNSD-TE50` (`test.parquet`) in Phase 4!
  - Partition `FUNSD-TR149` strictly by **document ID**: `89` fit/pool documents (used to train PCA/VQ codebooks and construct realistic cross-document retrieval candidate pools) vs `60` disjoint dev-evaluation documents!
  - Independent statistical unit = **document** (`N=60` dev docs; all patches/masks within a doc are aggregated to document level before 2,000-resample paired bootstrap!).
- **Experimental Design & Exact Bit Accounting:**
  - Extract frozen `DINOv2-wReg-B` embeddings for real masked entity regions (annotated `question`/`answer`/`header` boxes on `FUNSD-TR149` — enabling BOTH `DINOv2` feature distortion AND **independent content-level evaluation**: NER entity-type accuracy + character/word-length/token Jaccard preservation of the selected candidate patch!).
  - Construct realistic receiver drift: omit target patch packets, initialize receiver reconstruction $b$ from degraded/locally interpolated or nearest-context form patch; generate nested $K \in \{1, 4, 16, 64, 256\}$ candidate patch repairs **independently of the transmitted sketch** (from realistic cross-doc + local-perturbation retrieval pool containing genuinely helpful + plausible-distractor + harmful edits).
  - Transmit quantized Rademacher/CountSketch rows at exact total bit budgets $B \in \{32, 64, 128, 256\}$ bits per repaired patch (charging EVERY scale factor, quantization bit, row index, and metadata bit!).
  - Mandatory Baselines (identical candidate pools & exact bit budget $B$):
    1. **Naive Sketch Reuse** (select $\arg\max_k \widehat{\Delta}(e_k)$ if $>0$, else keep $b$).
    2. **Multiplicity-Aware Sketch Thresholding** (Bonferroni/sub-Gaussian $\tau(K, m_{\text{rx}})$ threshold adapting to $K$ and surviving rows $m_{\text{rx}}$).
    3. **Split-Sketch Independent Validation** (split the SAME total bit budget $B$: first $B_1$ bits nominate top-1 candidate, untouched $B_2 = B - B_1$ bits validate whether $\widehat{\Delta}_{\text{val}} > \tau_{\text{val}}$!).
    4. **Zero-Bit Receiver Confidence Baseline** (selects candidate using only receiver-visible local context similarity, 0 extra bits!).
    5. **LETHAL BASELINE — Equal-Bit Direct PCA + Vector Quantization (VQ)** (transmitter encodes clean `DINOv2` feature $x$ using PCA+k-means/product VQ fitted ONLY on the 89 fit docs into exact $B$ bits — NO knowledge of receiver $b$! — receiver decodes $\hat x_{\text{VQ}}$ and picks $\arg\min_k \|\hat x_{\text{VQ}} - (b+e_k)\|^2$!).
    6. **Oracle Candidate Selection** (upper bound selecting true $\arg\max_k \Delta(e_k)$).
- **Pre-Registered Pass Gates (ALL must hold):**
  1. Synthetic orthogonal-edit sanity check matches reviewer's exact false-acceptance table (`m=16: 1.064% -> 93.525%`, `m=32: 0.105% -> 23.605%`, `m=64: 0.0012% -> 0.311%`) to `< 1e-4`.
  2. On real `FUNSD-TR149` dev documents (`N=60`), Oracle best-candidate distortion improves monotonically with $K$, while Naive Sketch-selected true distortion **worsens by `>= 5%` relative** over a pre-registered $K$-interval AND false acceptance of harmful repairs rises by **`>= 10 pp`**.
  3. Split-sketch validation or multiplicity-aware thresholding removes **`>= 50%`** of that degradation at identical total bits, AND increasing $B$ (received rows) predictably shifts the optimal $K^\star$ rightward.
  4. **Communication Survival Gate:** Corrected sketch beats **Equal-Bit Direct PCA/VQ** by **`>= 3%` relative distortion** at **at least two adjacent rate points**, beats Zero-Bit Receiver Confidence, AND shows positive improvement on the independent content-level entity/OCR metric (not just DINO L2!).
- **Kill Conditions:** Direct PCA/VQ dominates sketches at every bit rate (`32..256` bits), OR real candidate correlations eliminate overfitting, OR zero-bit receiver confidence matches sketch verification, OR effect exists only in DINO distance with zero content-level gain.
