# Round 1 — Phase 4 Pre-Registered Small-Scale Mechanism Validation Plan

- **Locked Before Execution**: 2026-12-27 22:32 CST
- **Source of Selection**: Independent Blind Adversarial Review (`rounds/R1/reviews/R1_adversarial_review.md`), which killed 3 of 7 candidates (`Cand-1`, `Cand-5`, `Cand-7`) and cleared 4 distinct mechanisms (2 L1 + 2 L2, <=1 partially adjacent to legacy `prior_override`).
- **Dataset Hygiene Firewall (Mandatory)**:
  - **ZERO** reused natural-image/DAVIS confirmation benchmarks (`Clean300`, `Ext400`, `Test500`, `Common500`, `Kodak24`, prior `COCO`/`OpenImages`, `DAVIS30`) are used for confirmation.
  - Primary external real datasets: **`CORD-v2`** (CC-BY-4.0, `train` 800 + `val` 100 for dev; **`test` 100 LOCKED UNTOUCHED** until Phase 5 confirmation) and **`FUNSD`** (`train` 149 for dev; **`test` 50 LOCKED UNTOUCHED** until Phase 5 confirmation).
  - All evaluations log per-source-unit metrics (independent unit = 1 document / 1 scene template), paired across all methods and channel draws, with 2,000-resample source-level paired bootstrap 95% CIs.
- **Compute Budget Cap**: Total Phase 4 <= 3.0 GPU-hours (<= 45 GPU-min per experiment; GPUs 1 & 3 currently idle with ~60.5 GiB free each).

---

## Experiment 1: `R1-P4` (L2, Blind `Cand-3`, Rank #1) — Semantic Co-Survival vs Equal-Rate MDS Protection
- **Directory**: `experiments/R1-P4_cosurvival/`
- **Objects & Real Data**:
  1. Real `CORD-v2` multi-item receipts (`train`+`val` multi-item dev cohort; `test` locked): 4-packet $2\times 2$ logical grid encoding 2 menu item names + 2 prices with genuine distractor items & row-price binding ambiguity.
  2. Real `FUNSD` scanned forms (`train` 149 dev cohort; `test` 50 locked): frozen **`DINOv2-wReg-Base`** (`E/checkpoints/dinov2_wreg_base/`) visual embeddings of $2\times 2$ real form field crops (`question`/`answer` pairs vs distractors) under quantized bit budgets!
- **Observable Info & Timing**: Sender observes source representations + long-term channel co-survival probability $q \in \{0.1, 0.9\}$ (row vs column survival at identical 50% marginal rate, exact 2-of-4 surviving count, identical entropy) BEFORE packetization; NEVER observes realized mask. Receiver observes surviving packets + exact positions.
- **Primary Metric**: Pairwise binding/relation accuracy & F1 on true semantic pairs; contrast statistic $D = U_{12} + U_{34} - U_{13} - U_{24}$ under relation swap.
- **Equal-Budget Controls (strictly matched total transmitted bits $4R$ & received bits $2R$)**:
  1. `Fixed-Natural`
  2. `Fixed-Best-Dev`
  3. `Shuffled-Channel-q` (adaptive policy fed shuffled $q$, identical channel draws)
  4. **`MDS-(4,2)-HalfRate`** (lethal baseline: compresses all 4 packets to exact $R/2$ bits each and applies exact `(4,2)` MDS code so ANY 2 surviving packets recover all 4 entities at half rate!)
  5. `Diagonal-Duplication` (guarantees 2 fixed entities at $R/2$)
  6. `CoSurvival-Adaptive` (uses observable $q$ + source interaction score)
  7. `Geometry-Matched-Random-Relation` (null intervention separating H1 semantic complementarity from H2 spatial/decoder geometry)
  8. `Oracle-Mask` (diagnostic upper bound only).
- **Expected Direction**: Under H1, swapping the target relation reverses the sign of $D$ on $\ge 25\%$ of documents; `CoSurvival-Adaptive` beats `Fixed-Best-Dev` and `Shuffled-Channel-q`. Crucially, sweeping rate $R$ exposes whether `CoSurvival-Adaptive` beats `MDS-(4,2)-HalfRate` (and at which rate/SNR regime MDS overtakes co-survival!).
- **Min Meaningful Gain / Pass Gate**: Relation swap reverses sign of $D$ on $\ge 25\%$ of docs; `CoSurvival-Adaptive` beats `Fixed-Best-Dev` by $\ge +5.0$ pp AND beats `MDS-(4,2)-HalfRate` by $\ge +3.0$ pp in at least a clear realistic operating regime (with 95% paired bootstrap CI > 0).
- **Abandon Condition**: If geometry explains the preference (null random-relation retains advantage) OR `MDS-(4,2)-HalfRate` beats `CoSurvival-Adaptive` across ALL tested bitrates on real representations.

---

## Experiment 2: `R1-P3` (L1, Blind `Cand-6`, Rank #2) — Prior Amplification ($\alpha$) vs Evidence Attenuation ($\beta$) & Inverted-U Sender Value in Frozen `SD1.5`
- **Directory**: `experiments/R1-P3_prior_evidence/`
- **Objects & Real Frozen Generative Model**:
  - **Real Frozen `SD1.5 fp16`** (`E/checkpoints/sd15_fp16/`: VAE + UNet + CLIP text encoder) on GPU 3.
  - Controlled counterfactual scene-prompt / visual-evidence pairs (`N_dev=120` independent scene templates; `N_confirm=80` locked untouched) PLUS real `FUNSD` entity visual crops under rate/SNR-controlled latent corruption!
  - For each scene with context $C$ (inducing contextual prior $a$ favoring common fact $F=0$ over counterfactual $F=1$) and transmitted noisy/compressed VAE latent $Y$ at 3 calibrated evidence strengths $\lambda_1 < \lambda_2 < \lambda_3$, evaluate the frozen `SD1.5` UNet teacher-forced denoising log-likelihood ratio $\ell_{\text{SD1.5}}(Y, C)$ across matched noise timesteps (symmetric $\pm t$ evidence intervention!).
- **Primary Metrics**:
  1. Held-out Negative Log-Likelihood (NLL) & Brier score of factual posterior calibration.
  2. Estimated $(\alpha, \beta)$ stability across independent context vs channel-rate sweeps.
  3. 2-attribute sender bit-allocation factual recovery accuracy (0–1 loss) AND log-loss vs prior conflict strength $s$.
- **Controls**:
  1. Raw uncalibrated `SD1.5` ELBO logit
  2. **`Global-Temp-Scaling`** (lethal baseline: single temperature $\tau(a+t)$)
  3. `Prior-Only` / `Evidence-Only` logistic calibration
  4. `Separate-Alpha-Beta` ($\alpha a + \beta t + \gamma$)
  5. Sender baselines: `Naive-Max-Surprise`, `Temp-Calibrated-Sender`, `$(\alpha,\beta)$-Aware-Sender`, and `Explicit-Digital-Bypass` (spending same bits on explicit fact symbol).
- **Min Meaningful Gain / Pass Gate**: `Separate-Alpha-Beta` reduces held-out NLL by $\ge 5\%$ relative to `Global-Temp-Scaling` (95% CI > 0); $(\alpha, \beta)$ separate cleanly under independent interventions; sender allocation peak shifts predictably with $\lambda$ and beats `Naive-Max-Surprise` by $\ge 5\%$ factual accuracy on 0–1 loss (explicitly contrasting log-loss behavior!).
- **Abandon Condition**: If `Global-Temp-Scaling` explains $\ge 95\%$ of the NLL gap OR $(\alpha,\beta)$ are non-identifiable OR the inverted-U disappears on actual sender allocation decisions.

---

## Experiment 3: `R1-P6` (L2, Blind `Cand-2`, Rank #3) — Channel-Dependent Query Switching in Active Semantic Verification on Real `CORD-v2` Receipts
- **Directory**: `experiments/R1-P6_active_verif/`
- **Objects & Real Data**: Real multi-field `CORD-v2` receipts (`train` 800 for dev/fitting + `val` 100 for dev-eval; **`test` 100 LOCKED** for Phase 5). Dependency graphs are extracted directly from real receipt arithmetic & structure (`menu.price`, `menu.cnt`, `subtotal`, `tax`, `service`, `discount`, `total`, `cash`, `change` — ZERO hand-crafted 2.6 multipliers!).
- **Observable Info & Timing**: Receiver observes noisy first-pass field candidate posteriors + predicted refinement-channel crossover error $e \in [0, 0.30]$ before selecting 1 binary verification query (costing $\lceil\log_2 M\rceil$ reverse index bits + 1 forward bit). Transmitter returns noisy 1-bit answer over BSC($e$).
- **Primary Metrics**:
  1. Fraction of held-out receipts exhibiting genuine optimal-query ranking reversal across $e \in [0, 0.25]$.
  2. Residual factual field errors after 1 verification query (and relative error reduction over `Fixed-Channel-Indep-VoI`).
  3. Spurious edit propagation rate on real/counterfactual receipts where strict arithmetic coupling is violated (e.g., unobserved rounding/discount).
- **Equal-Overhead Controls**:
  1. `No-Verification`
  2. `Max-Marginal-Uncertainty`
  3. **`Fixed-Channel-Indep-VoI`** (lethal baseline: picks query assuming $e=0$, uses exact true-$e$ Bayes update!)
  4. `Shuffled-Channel-e` (VoI selector given shuffled $e$, true $e$ for decoding)
  5. **`Channel-Aware-VoI`** (exact 1-step Bayesian VoI at observable $e$)
  6. **`Equal-Bit-Forward-FEC`** (spends the $\lceil\log_2 M\rceil + 1$ bits on forward error protection of initial fields instead of interactive query!)
- **Min Meaningful Gain / Pass Gate**: $\ge 15\%$ of held-out receipts show genuine query-ranking reversal across $e \in [0, 0.25]$; `Channel-Aware-VoI` reduces residual factual errors by $\ge 5\%$ relative to `Fixed-Channel-Indep-VoI` (95% paired bootstrap CI > 0); clearly quantify trade-off vs `Equal-Bit-Forward-FEC` and counterfactual spurious-edit failure rate.
- **Abandon Condition**: Reversal rate $< 15\%$ OR error reduction $< 5\%$ over `Fixed-Channel-Indep-VoI` OR `Equal-Bit-Forward-FEC` dominates across all $e$.

---

## Experiment 4: `R1-P1` (L1, Blind `Cand-4`, Rank #4) — Survival of Optimal Factual Allocation under Progressive Context-Conditional Realism Constraints
- **Directory**: `experiments/R1-P1_rdp_factuality/`
- **Objects & Real Data**:
  1. Real `CORD-v2` receipts (`train` 800 fit + `val` 100 dev-eval; **`test` 100 LOCKED**): 4 genuine rare binary factual attributes with verified positives AND verified negatives (`sub.discount_price` ~6%, `sub.service_price` ~13%, `tot.creditcardprice` ~15%, `tot.menuqty_cnt` ~27%), paired with real context strata $C$ (menu count, total price tier, tax presence, cash presence) and compressed neural/logistic receiver posteriors $\eta(Y)$.
  2. Real `FUNSD` scanned forms (`train` 149 dev; `test` 50 locked) with frozen `DINOv2-wReg-Base` visual embeddings under rate bottleneck predicting 3 rare document-structure attributes.
  3. Exact-posterior controlled synthetic ladder sweeping context granularity $|C| \in \{1, 2, 4, 8, 16, 32, 64\}$ to isolate exact theoretical collapse rate!
- **Primary Metrics**: False factual insertion rate, false factual deletion rate, total factual error, rare-event F1, context-conditional TV divergence, and **% relative factual error reduction vs Posterior Sampling** across the constraint ladder:
  - Rung 0: `Posterior-Sampling` ($q=\eta$)
  - Rung 1: `Global-Marginal-OT` ($\mathbb{E}[q]=\pi$)
  - Rung 2: `Coarse-Context-Quota` (lethal baseline: context-stratified ranking)
  - Rung 3: `Fine-Context-Quota` ($\mathbb{E}[q\mid C_{\text{fine}}] = P(F=1\mid C_{\text{fine}})$)
  - Rung 4: `Joint-Context-Quota` ($\mathbb{E}[q\mid C_{\text{fine}}, F_{\text{other}}]$)
  - Lower Bound: `Bayes-MAP` (violates realism).
- **Min Meaningful Gain / Pass Gate**: Retains $\ge 20\%$ relative factual error reduction over `Posterior-Sampling` under fine contextual constraints across $\ge 3$ rare attributes without subgroup TV degradation.
- **Abandon Condition**: Gain collapses below $5\%$ once realistic fine context constraints are enforced (in which case we publish the exact collapse law internally and kill `R1-P1`!).
