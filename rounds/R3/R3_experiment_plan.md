# Round 3 — Pre-Registered Phase 4 Mechanism Experiment Plan

- **Date:** 2026-12-28
- **Basis:** Blind adversarial review (`rounds/R3/reviews/R3_adversarial_review.md`, `task-572`) audited all 7 anonymized Round 3 counterexamples with exact rational Python verification and stress tests, advancing **2 candidates** (`R3-Cand-2` -> `R3-P1`, Rank 1, `35/40`; `R3-Cand-1` -> `R3-P2`, Rank 2, `33/40`), killing 2 (`R3-Cand-3`, `R3-Cand-5`), and deferring 3 (`R3-Cand-6`, `R3-Cand-4`, `R3-Cand-7`). Per strict anti-padding discipline, the other 2 experimental slots are left unused.
- **Continuation Budget Compliance:** `0/2` R1/R2 continuations (100% brand-new scientific mechanisms and decision variables).
- **Locked Clean Holdouts (STRICTLY UNTOUCHED in Phase 4):**
  - `CLINC150-CONFIRM-TEST` (`clinc150/clinc150_confirm_test_clean.json`, 5,500 utterances: 4,500 ID + 1,000 OOS)
  - `FSDD-HOLD-2SPK` (`fsdd/fsdd_holdout_2spk_manifest.json`, 1,000 wavs: `theo`, `yweweler`)
  - `CORD-V2-TEST100` (`cord_v2/test_structured.json`)
  - `FUNSD-TE50` (`funsd/test.parquet`)
- **Hardware Assignment:** Both `R3-P1` and `R3-P2` run strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `0` GPU-min, max 20 wall-min each).
- **Universal Reproducibility & Confirmation Readiness:**
  - Both scripts (`run_experiment.py`) MUST implement deterministic `--mode dev` (STRICTLY never reading locked confirm files, verified via allowlist + file-access log in `sanity_check.json`) AND a clean, frozen-artifact guarded `--mode confirm` so if either passes ALL Phase-4 gates AND independent Phase-5 audit (`R3-AUDIT`), we can execute our first single-shot locked holdout confirmation on `CLINC150-CONFIRM-TEST` / `FSDD-HOLD-2SPK`!

---

## `R3-P1` (`R3-Cand-2` / `R3-A Q1`) — When Exact Posterior Sampling Reverses Downstream Decision Informativeness
- **Layer:** L1 + L2
- **Output Dir:** `experiments/R3-P1_posterior_blackwell/`
- **Core Hypothesis:** Even when a raw communication channel strictly dominates another in Blackwell order and a generative receiver performs **exact empirical posterior sampling** $X' \sim P(X \mid M)$ (preserving identical marginal realism $P(X') \equiv P(X)$ and strictly increasing factual agreement $P(Y'=Y)$), an optimal Bayes downstream classifier reading $X'$ without observation provenance can suffer **strictly worse log-loss, Brier score, and Bayes classification error** — AND we test whether this phenomenon occurs **naturally** (without synthetic state balancing or manufactured anticorrelation!) across a pre-registered suite of real natural-language (`CLINC150-DEV-VAL`) and speech (`FSDD-DEV-4SPK`) evidence-view pairs, plus measure how many provenance bits suffice to eliminate any observed inversion!
- **Pre-Registered Parts:**
  - **Part A (Exact 6-State Witness & Operator Spectrum):** Reproduce exact witness (`P(Y'=Y): 0.541667 -> 0.555556`, Brier `0.234375 -> 0.236111`, log-loss `0.954434 -> 0.959344`, Bayes err `0.375 -> 0.388889`, exact identity `B_s - B_w = (1-p)(5p-3)/108` over 101 `p`-grid points, provenance recovery `0.918296 / 0.222222 / 0.333333`) to `< 1e-12`, plus characterize the **general binary operator criterion** `2p(1-p)<u,v> + (1-p)^2 ||v||^2 < 0` and minimum partial-provenance bit-rate $I(B_{\text{prov}}; \text{tag})$ needed to restore monotonicity!
  - **Part B (Pre-Registered Natural Prevalence Audit on `CLINC150-TR-CLEAN` / `CLINC150-DEV-VAL`, Zero Cherries):**
    - Pre-register a fixed, explicit bank of **12 natural binary target/view families** on `CLINC150` (using `CLINC150-TR-CLEAN` strictly to fit models and discrete cell partitions, evaluating via cross-fitting on `CLINC150-DEV-VAL`, NEVER touching `CLINC150-CONFIRM-TEST`!):
      - Targets: the 10 official CLINC150 semantic domains (each vs rest, plus `in-scope vs OOS` and a balanced 5-domain vs 5-domain split -> 12 prespecified targets!).
      - Two genuinely distinct, pre-registered evidence views `(S, T)` per utterance:
        - **View Pair 1 (Standard Redundant Views — Expect Positive Alignment `<u,v> > 0`):** Word unigram/bigram classifier `S` vs character 3–5-gram classifier `T` (discrete calibrated quantiles/bins).
        - **View Pair 2 (Complementary / Disjoint-Span Views):** First-half-of-utterance lexical predictor `S` vs second-half-of-utterance lexical predictor `T`.
        - **View Pair 3 (Residualized / Orthogonalized Multi-Model Views — e.g. Specialist-A vs Specialist-B trained on disjoint domain/feature subsets or error-orthogonal views):** Testing whether natural specialization creates negative conditional residual alignment `<u,v> < 0` WITHOUT artificially rebalancing target labels or modifying natural test frequencies!
    - For EVERY prespecified `(target, view_pair)` across `p in {0.65, 0.75, 0.85}` (`0.75` primary): compute exact empirical cross-fitted cell distributions `P(S, T, Y)` (preserving 100% natural empirical frequencies!), compute exact analytical weak/strong/provenance-aware posterior-sampling kernels `K_w, K_s`, report exact `<u,v>`, factual agreement diff, Brier diff, log-loss diff, Bayes classification-error diff, provenance recovery fraction, and **multiplicity-adjusted (Holm-Bonferroni across all prespecified tests!) 2,000-resample paired bootstrap 95% CIs**!
    - Also report the exact prevalence fraction (`k / total prespecified families`) exhibiting the inversion!
  - **Part C (Secondary Real-Speech Prevalence Audit on `FSDD-DEV-4SPK`, 4-Fold LOSO):**
    - Pre-register 4 natural binary digit targets (e.g., `even vs odd`, `digit < 5 vs >= 5`, `low-freq-heavy digits`, `fricative-onset digits`) with disjoint spectral views (low-band `<1.5 kHz` vs high-band `>=1.5 kHz` acoustic classifiers, 4-fold LOSO, speaker-clustered reporting, ZERO touch on `theo`/`yweweler`!).
- **Pre-Registered Pass Gates (Reviewer's Exact Strict Gates):**
  1. Exact 6-state witness & operator identity verified to `< 1e-12`.
  2. On natural un-rebalanced empirical distributions (`CLINC150-DEV-VAL` / `FSDD-DEV-4SPK`), **at least 2 independent prespecified target/view families** simultaneously achieve:
     - Factual agreement improvement `>= +0.5 pp`,
     - Downstream Bayes Brier deterioration `>= +0.001`,
     - Downstream Bayes log-loss deterioration `>= +0.002 bits`,
     - Multiplicity-adjusted paired bootstrap 95% CIs strictly excluding zero on all three!
  3. Observation provenance removes `>= 80%` of the downstream deterioration (and compute exact partial-provenance bit cost).
  4. Effect survives across at least **two adjacent `p` values** in `{0.65, 0.75, 0.85}` under 100% natural frequencies.
- **Kill Condition:** Zero natural prespecified families meet the gates (proving that natural multi-view AI sensors are overwhelmingly positively aligned `<u,v> > 0`, so the exact posterior-sampling Blackwell inversion is a **theoretical boundary / anti-aligned-view theorem** rather than a common natural-sensor phenomenon!).

---

## `R3-P2` (`R3-Cand-1` / `R3-B Q1`) — Credible Disagreement: Non-Monotonic Verification Hump & Zero Immediate Classification Value
- **Layer:** L2
- **Output Dir:** `experiments/R3-P2_credible_disagreement/`
- **Core Hypothesis:** On real natural-language (`CLINC150-DEV-VAL`) and real speech (`FSDD-DEV-4SPK`) multi-view systems with **imperfect verifiers**, improving the remote communication channel (`p` from `0.48` down to `0.02`) causes optimal expensive AI verification frequency to exhibit a **sharp low–high–low hump** (`>= 10 pp` above both endpoints!), with an intermediate channel operating point where communication yields **near-zero immediate unverified classification gain** (equivalence within `±0.5 pp`) yet strictly reduces total verification-aware decision risk (`>= 0.010` over local-only AND `>= 0.005` over the **lethal state-blind jointly optimized Bayesian deferral baseline**), surviving BOTH 3-bit AND 5-bit soft-decoded repetition codes!
- **Pre-Registered Parts:**
  - **Part A (Exact 3-Bit & 5-Bit Analytical + Imperfect Verifier Audit):** Reproduce the exact `[3,1,3]` witness (`0% / 40.2548% / 0%`, risks `0.200000 / 0.168153 / 0.041089`, codeword distance table `0.136414` vs state-blind `0.149293`), the 5-bit repetition table (`2.829% / 38.049% / 0%`), and the imperfect-verifier sensitivity table (`e=0, 2, 5, 10%`) to `< 1e-12`.
  - **Part B (Real `CLINC150` Multi-View Verification Study — `CLINC150-TR-CLEAN` + `CLINC150-DEV-VAL`, ZERO Holdout Touch):**
    - Split `CLINC150-TR-CLEAN` (`15,095`) strictly into `model_train` (`11,000`) and `cal_dev` (`4,095`, for fitting out-of-fold conditional likelihoods `P(L, X, V_err | Y)` and selecting operating cost `c` & channel operating points!). Evaluate cleanly on `CLINC150-DEV-VAL` (`3,100` utterances, NEVER touching `CLINC150-CONFIRM-TEST`!).
    - Test **TWO pre-registered real tasks** on `CLINC150`:
      1. **Task 1 (Reviewer's Primary Task — `In-Scope vs OOS` with natural asymmetric wrong-execution cost)** — explicitly checking base-rate calibration (`3.2%` OOS in dev val; normalize loss scale cleanly so wrong-OOS-execution cost vs deferral cost matches real safety stakes!).
      2. **Task 2 (Balanced Real Semantic Routing — 5 Official Domains vs 5 Official Domains on ID utterances, `N=3,000`, exact ~50/50 natural balance identical across dev & confirm splits!)** — eliminates any base-rate shift between dev and confirm while using 100% real natural text!
    - **Three Real Models (NO oracle verifier cheating!):**
      - Local edge classifier `L`: lightweight character n-gram linear model (trained on `model_train`; lower accuracy, fast).
      - Remote sensor classifier `X`: independent word-level lexical model (trained on `model_train`; higher accuracy, transmitted via `3-bit` and `5-bit` soft-decoded repetition over BSC with `p in {0.48, 0.44, 0.38, 0.30, 0.20, 0.10, 0.02}`!).
      - **Real Imperfect Expensive Verifier `V`**: strong combined char+word+bigram+L2-MLP/calibrated ensemble model trained on `model_train` (genuinely imperfect — measure its REAL conditional residual error `e(L, X)` on disagreements!).
      - Also evaluate an **oracle verifier upper bound** purely as a diagnostic contrast!
    - **Lethal Equal-Resource Baselines (exact finite-channel analytical integration over all `2^3=8` and `2^5=32` received words per utterance!):**
      1. `Local-Only` (never uses remote channel, optimal local-only deferral allowed).
      2. `Unverified-Bayes` (uses full received-word likelihoods + local `L` with ZERO verification, measuring pure immediate classification value!).
      3. **`LETHAL BASELINE — State-Blind Jointly Optimized Bayesian Deferral`**: observes full received 3-bit / 5-bit word `R` + local `L` (infers channel state implicitly from word Hamming weight!) with calibrated conditional verifier error, optimizing a SINGLE static policy across the channel-state mixture! Also evaluate **matched-expected-verification-budget** comparison!
      4. **`Channel-Aware Optimal Deferral`**: observes `(L, R, p)` with calibrated out-of-fold likelihoods and conditional verifier error `e(L, R, p)` (zero test-label peeking!).
      5. `Temperature-Scaled / Majority-Vote` ablations to verify soft received-word likelihoods vs naive hard majority!
  - **Part C (Secondary Real-Speech Replication on `FSDD-DEV-4SPK`, 4-Fold LOSO):**
    - Binary task (`digit < 5 vs >= 5`, exact 50/50 balance across all speakers!).
    - Local edge model `L`: degraded narrowband low-pass acoustic classifier; Remote sensor `X`: high-frequency/clean spectral classifier transmitted via 3-bit and 5-bit BSC; Real Imperfect Verifier `V`: full-spectrum combined RBF-kernel classifier! Strict 4-fold LOSO on `{george, jackson, lucas, nicolas}`, ZERO touch on `theo`/`yweweler`!
- **Pre-Registered Pass Gates (Reviewer's Exact Strict Gates — Evaluated on Primary Task with REAL Imperfect Verifier):**
  1. Exact 3-bit, 5-bit, and imperfect-verifier analytical tables reproduced to `< 1e-12`.
  2. **Non-Monotonic Verification Hump:** Intermediate verification rate exceeds BOTH low-SNR (`p=0.48`) and high-SNR (`p=0.02`) endpoints by **`>= 10.0 pp`** (95% utterance-level paired bootstrap CI strictly `> 0`) for BOTH 3-bit AND 5-bit codes!
  3. **Zero/Negligible Immediate Classification Value (TOST Equivalence Test!):** At a dev-selected intermediate `p*`, unverified classification accuracy gain over `Local-Only` lies strictly within **`±0.5 pp`** via formal two one-sided equivalence test (90% CI inside `[-0.5, +0.5] pp`), while verification-aware risk improves by **`>= 0.010`** absolute over `Local-Only` (95% CI strictly `> 0`)!
  4. **Beats Lethal State-Blind Baseline:** Channel-aware optimal deferral reduces mixture risk by **`>= 0.005`** absolute over the **State-Blind Jointly Optimized Bayesian Deferral** baseline (95% CI strictly `> 0`) at BOTH equal cost AND matched verification budget!
  5. **Survives Real Imperfect Verifier & 5-Bit Code** (and report FSDD acoustic replication cleanly as secondary cross-modality evidence!).
- **Kill Conditions:** Hump vanishes under real imperfect verifier or at 5 bits, OR state-blind Bayesian deferral comes within `< 0.005` risk throughout, OR immediate classification gain is NOT negligible (`> 0.5 pp`) everywhere verification helps!
