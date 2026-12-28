# Round 5 Pre-Registered Experimental Plan (`R5_experiment_plan.md`)

**Date**: 2026-12-28 CST  
**Branch**: `explore/semcom-lead-20261227`  
**Blind Adversarial Review Source**: `rounds/R5/reviews/R5_adversarial_review.md` (`R5-REV`)

## 1. Round-5 Blind-Review Disposition (Refusing to Pad Empty Slots)
Out of 12 Round-5 cleanroom proposals (7 deduplicated anonymized candidates reviewed by `R5-REV`):
- **ADVANCED (2/7 — BOTH immune to zero-pilot receiver CSI & all 4 R1–R4 strong-baseline laws!)**:
  1. **`R5-P1`** (`Blind-1` = `R5-B3`, **35/40**): **Channel-Conditioned Visual Context Retrieval** — how spatial erasure geometry ($r$ row vs column bursts at identical 50% marginal reliability) × real source conditional compressibility ($h$) determines when 1 charged feedback bit to a decoupled remote archive beats ANY demand-blind universal joint syndrome encoder!
  2. **`R5-P2`** (`Blind-5` = `R5-B1`, **34/40**): **When Should a Semantic Transmitter Abandon Successive Refinement / Matryoshka Learning?** — how channel horizon predictability ($\rho$ vs $1-\rho$ at identical 50% mean delivery) × real semantic non-refinability ($G_{\text{refine}}$) determines when 1 charged delayed feedback bit beats ANY unrestricted optimal progressive/nested encoder (+1 reliable forward bit, oracle receiver CSI) under BOTH exact-match and graded losses!
- **DEFERRED (2/7)**: `Blind-3` (`R5-C2`, beaten by fixed causal XOR under equal energy), `Blind-6` (`R5-A2`, needs verified pretrained VAR clean-reconstruction accuracy & continuous-loss interaction).
- **KILLED (3/7)**: `Blind-2` (`R5-A3`, globally optimal 1-bit ranking quantizer has 0 consistency gap), `Blind-4` (`R5-A1`, all 3 regimes reproduced by channel-aware posterior quantization), `Blind-7` (`R5-D3`, spatial reservations match with zero advantage).

## 2. Newly Acquired Clean External Benchmarks (Requirement IV — Zero Local Overlap)
1. **`LEVIRCD256-DEV1024`** (`886b6225acb0df21`) / LOCKED **`LEVIRCD256-CONFIRM2048`** (`4b2ece9e34fffe93`) — 0 image-hash overlap. Note: cluster bootstrap by BOTH crop unit AND conservative 16-crop parent-tile blocks (64 dev tiles)!
2. **`OSCD-RGB-DEV14`** (`60efd69874d38517`) / LOCKED **`OSCD-RGB-CONFIRM10`** (`22844e3529f15072`, CC-BY-4.0) — 14 independent multi-temporal satellite cities for cross-domain city-level validation (0 overlap).
3. **`CHARTQA-TBL-DEV1056`** (`0ba028aecd00721c`) / LOCKED **`CHARTQA-TBL-CONFIRM1508`** (`10d33017c09f012e`, GPL-3.0) — 1,056 unique real numerical chart CSV tables (0 byte-hash overlap).
4. **`CELEBA20K-DEV2451`** (`eae61c364bf82c43`) / LOCKED **`CELEBA20K-CONFIRM2440`** (`7ac956a0e13b48ee`) — 2,451 real 40-attribute human facial profiles (0 image-hash overlap; note explicitly if identity ID column is absent).
5. Existing clean **`CLINC150-TR-CLEAN-V2`** / **`CLINC150-DEV-VAL`** for the naturally nested `Domain → Intent` negative control (`CLINC150-CONFIRM-TEST-V2` stays SEALED).

## 3. Pre-Registered Non-Negotiable Dev Gates (Verbatim from `R5-REV`)

### `R5-P1`: Channel-Conditioned Visual Context Retrieval (`experiments/R5-P1_context_retrieval/`, CPU)
- **Visible Information & Fairness**:
  - 4 physically separate cameras observe 2×2 spatial quadrants of the current scene (`imageB`/`image2`); historical archive holds all 4 quadrants of the earlier scene (`imageA`/`image1`), NEVER sees current images directly.
  - **CRITICAL `R5-REV` ANTI-CHEAT RULE**: Construct fixed binary descriptors **independently** from `imageA` (archive) and `imageB` (current) (e.g., deterministic per-quadrant block intensity/edge/texture hash descriptors — NEVER manufacture BSC noise directly from ground-truth change masks!). Use ground-truth change masks `label`/`mask` ONLY as external semantic complexity stratification & downstream change-detection evaluation!
  - Deadliest equal-resource baseline: **Demand-Blind Globally Optimized Joint Archive Syndrome Encoder** granted **`+1` guaranteed reliable forward bit** ($2n+1$ vs $2n$ forward + 1 feedback), **ALL 4 current camera views** at decoder (generous upper-bound side info for blind!), exact empirical source & erasure distributions, and non-systematic cross-region linear/parity syndrome optimization!
  - Separate **Metadata Leakage / Transport Audit** (`P1-G5`): explicitly evaluate when archive is physically decoupled (zero free camera-arrival metadata) vs co-located with transport ACKs (metadata already reveals surviving subset -> 0 incremental feedback value), plus feedback latency/energy charge!
- **Gates (`P1-G1..G5`)**:
  - `P1-G1` (Analytical): Reproduce exact finite-block bound `<= 45.0121%` vs `>= 87.3000%` (certified separation `>= 42.2879 pp`), exact $n=64$ table (`p=0.10..0.30`), and complete achievable + converse proofs for all 3 asymptotic regimes ($h<1/2$, $1/2<h<2/3$, $h>2/3$).
  - `P1-G2` (Real-data advantage on `LEVIRCD256-DEV1024` + cross-domain `OSCD-RGB-DEV14`): `>= 10 pp` exact-recovery improvement over the strongest demand-blind joint syndrome encoder (+1 reliable forward bit!), with 95% cluster-bootstrap lower bound `>= 5 pp` (verified under BOTH crop-level AND 16-crop tile-block clustering on LEVIR!).
  - `P1-G3` (Entropy interaction): High-complexity (high empirical conditional change entropy) advantage exceeds low-complexity advantage by `>= 8 pp` (95% CI > 0).
  - `P1-G4` (Geometry reversal on asymmetric real sources): Opposite specialization policies (`row` vs `column`) on asymmetric equal-marginal channels ($r=0.9$ vs $r=0.1$, 50% per-quadrant delivery) EACH beat the wrong orientation by `>= 8 pp` on BOTH spatially preserved real images AND spatially shuffled control!
  - `P1-G5` (Practicality & metadata boundary): Advantage survives charged feedback bit, noisy feedback (3% flip), latency/energy accounting, AND explicitly characterizes the decoupled-archive vs shared-metadata boundary.

### `R5-P2`: Abandoning Successive Refinement / Matryoshka Learning (`experiments/R5-P2_abandon_refinement/`, CPU)
- **Predefined Real Task Pairs (FROZEN BEFORE MEASURING ANY REFINEMENT GAP!)**:
  - **Real Task Pair 1 — `ChartQA` Numerical Tables (`CHARTQA-TBL-DEV1056`)**: Filter deterministically to valid numeric tables with $\ge 4$ rows (taking the first valid numeric column).
    - **Compact Task $A$ (3 bits, 8 states)**: `(argmax_pos among first 4 rows [2 bits], top_above_2x_median [1 bit])`.
    - **Detailed Task $B$ (5 bits, 32 states)**: `(pairwise comparisons among non-leading rows 1..3 [3 bits], bottom_spread_quartile [2 bits])` — wait, to keep exact joint-distribution optimization tractable & clean without sparsity, define exact discrete alphabets: **Compact $A$ (4 states = 2 bits: `argmax_pos` among 4 rows)** and **Detailed $B$ (12–16 states = 4 bits: quantized values/ranks of the 3 non-argmax or last-3 rows, specifically `sign(v1-v2), sign(v2-v3), sign(v1-v3)` [6 valid rankings] × `median_bin(2)` = 12 states)**!
    - **Nested Control on `ChartQA`**: $A_{\text{nest}}$ = `argmax_pos` (4 states), $B_{\text{nest}}$ = full 4-row permutation rank (24 states; strictly determines $A_{\text{nest}}$!).
  - **Real Task Pair 2 — `CelebA` 40 Real Visual Attributes (`CELEBA20K-DEV2451`)**:
    - **Compact Task $A$ (2–3 bits, 8 states — Apparel/Accessories)**: `(Eyeglasses, Wearing_Hat, Wearing_Earrings)` -> 8 states (or 3 balanced attributes: `(Wearing_Lipstick, Eyeglasses, Wearing_Hat)` — wait: pick 3 well-populated distinct-concept attributes from CelebA's official list: **`(Smiling, Wearing_Earrings, Male)`** vs **`(Black_Hair, Wavy_Hair, Bangs, Arched_Eyebrows)`**? Let's pick TWO genuinely semantically distinct attribute groups with high entropy BEFORE inspecting any joint frequencies: **Compact $A$ (3 bits = 8 states, Lower-Face Expression/Mouth): `(Smiling, Mouth_Slightly_Open, Big_Lips)`** vs **Detailed $B$ (4 bits = 16 states, Upper-Face/Hair Frame): `(Black_Hair, Blond_Hair, Wavy_Hair, Bangs)`** — 100% semantically orthogonal regions of the same real face!).
    - **Nested Control on `CelebA`**: $A_{\text{nest}}$ = `(Smiling, Mouth_Slightly_Open)` (4 states), $B_{\text{nest}}$ = `(Smiling, Mouth_Slightly_Open, High_Cheekbones, Narrow_Eyes)` (16 states; strictly contains $A_{\text{nest}}$!).
  - **Real Naturally Nested Negative Control 3 — `CLINC150` (`CLINC150-DEV-VAL`, 3,000 ID rows)**:
    - $A_{\text{nest}}$ = `Domain` (10 official CLINC domains), $B_{\text{nest}}$ = `Intent` (150 official intents; $H(\text{Domain} \mid \text{Intent}) = 0$!).
- **Deadliest Equal-Resource Baseline**:
  - **Unrestricted Globally Optimized Progressive/Nested Encoder (`Blind-Progressive,+1`)** granted `+1` guaranteed reliable forward bit (`(n_1+1, n_2+1)` nested partitions — solved via exact dynamic programming / MILP / HiGHS LP / branch-and-bound with **certified worst-case optimality gap `<= 1e-4`**!), arbitrary nonlinear mixtures of $(A, B)$, Bayes-optimal joint decoding, and oracle receiver CSI!
  - Plus separate comparison against **Causal Transport-History Baseline** (`P2-G6`: when sender already observes previous packet's delivery length via free transport ACK!).
- **Gates (`P2-G1..G6`, all utilities normalized to `[0, 1]` by full-information utility)**:
  - `P2-G1` (Genuine refinement gap): $G_{\text{refine}} = \frac{1}{2}(U_s^* + U_l^*) - U_{\text{progressive}}^* \ge 0.05$ on **BOTH** independently predefined real task pairs (`ChartQA` and `CelebA`) with certified optimizer gap `<= 1e-4`!
  - `P2-G2` (Charged switching advantage): $G_{\text{switch}} = U_{\text{adaptive}}^* - U_{\text{blind},+1}^* \ge 0.03$ normalized utility with 95% paired source-unit bootstrap lower bound `>= 0.015` (evaluated strictly on held-out folds!).
  - `P2-G3` (Nesting negative control): Gain `<= 0.01` on naturally nested tasks (`CLINC150` Domain→Intent AND `ChartQA`/`CelebA` nested controls).
  - `P2-G4` (Channel prediction sweep): Gain `<= 0.01` at $\rho=0.5$, rising toward $\rho \in \{0.05, 0.95\}$ with reversed representation choice at the two extremes (identical 50% mean delivery); reproduce exact toy threshold $q > 0.66764$ and $1.21250$ vs $\le 1.00073242$.
  - `P2-G5` (Graded-loss robustness): Retain `>= 50%` of the hard exact-match switching advantage under **graded/partial-credit losses** (per-bit Hamming accuracy for CelebA & ChartQA, plus log-loss/Brier score!).
  - `P2-G6` (Causal transport-history audit): Explicitly compare against a blind encoder granted free previous-packet delivery history (distinguishing representation-switching value from purchased-feedback-bit value!).
