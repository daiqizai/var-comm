# R26-P1 (`Blind-2`) Pilot Report: Bayesian Team Games for Distributed Nonlinear Specialist Assignment Under Correlated Multicast

- **Experiment ID**: `R26-P1` (`Blind-2`: Specialist–Generalist–ParM–Soft-Specialist Phase Diagram)
- **Final Verdict**: **`KILL_STOP-S2_GENERALIST_DOMINATED`** (Strict verbatim `S2` gate failed due to **`0/4`** tiers clearing in unknown-domain **Protocol U**, despite a decisive **`2/4`–`3/4`** phase transition in dual-task **Protocol M** and **`+11.4` to `+15.9 pp`** specialist wins in frozen `DINOv2-wReg-B` `S5`; `S3–S5` completed inside budget and labeled `POST_KILL_DIAGNOSTIC_ONLY` per `R26_adversarial_review.md`).
- **Compute & Resource Audit**: Strictly **`CUDA_VISIBLE_DEVICES=1`** (`NVIDIA A800-SXM4-80GB`), single-threaded CPU (`OMP/OPENBLAS/MKL/NUMEXPR=1`), total wall-charged time **`768.90 s` (`12.82 GPU-min <= 14.0 GPU-min` ceiling)**, peak VRAM **`8.91 GiB`**, every stage (`S1..S5`) completed within its cumulative cap (`21.64/120s`, `374.07/420s`, `491.31/580s`, `676.61/700s`, `768.90/840s`).
- **Firewall Compliance**: **`0 / 18`** locked confirmation holdouts opened; **`0 / 5,000`** `RESERVED-CONFIRM` CIFAR-100 test images opened or evaluated (sealed index SHA-256: `93584154d2c889b64bf6b0f5995a43b5a41a67a4b0cbaf0d5bf3bf0936a6abca`); **`0 / 128`** reserved COCO confirmation filenames and **`0 / 3,057`** historical COCO IDs opened; `0` Git commands executed; `0` writes outside `experiments/R26-P1_team_specialist_multicast/`.

---

## Executive Summary of Scientific Findings

This hardened pilot maps the exact **Specialist–Generalist–ParM–Soft-Specialist Phase Diagram** under correlated erasure multicast where individual worker marginals (`p_i ≡ 0.50`) and survival counts (`E[|S|] ≡ 2.0`, `I(|S|; Regime) ≡ 0`) carry **zero information** about the channel regime:

1. **Exact Linear Null Control (`S1`, Theorem 1 — PASS)**: For linear PCA-128 classifiers under MDS coding `(W_A, W_B, W_A+W_B, W_A+2W_B)`, Vandermonde decoding recovers `(W_A x_A, W_B x_B)` across all 6 surviving 2-of-4 pairs with **`max_abs_err = 8.33e-17 <= 1e-6`** and **`0.0000 pp`** adaptation gap (`20.64%` in both Regimes X and Y). Channel-adaptive specialization is strictly a **nonlinear** phenomenon.
2. **Sharp Phase Split Between Known Dual-Task (`Protocol M`) and Unknown Single-Domain (`Protocol U`) (`S2` — `KILL_STOP-S2_GENERALIST_DOMINATED`)**:
   - **Protocol M** (`2,500` disjoint `(x_A, x_B)` pairs, exact `<= 1.75%` param & MAC parity): Exhibits a textbook monotonic phase transition across $C \in \{20\text{K}, 60\text{K}, 180\text{K}, 540\text{K}\}$. Against `Gen_split(2×0.5C)`, **`3/4`** tiers clear $\Delta_{\text{crit}} + 1.5\text{ pp}$ (`+4.51, +3.52, +2.34, -0.19 pp`). Against the **strongest** generalist `max(Gen_split, Gen_shared)`, **`2/4`** tiers clear `+1.5 pp` (`20K: +2.82 pp [+2.06,+3.57]`, `60K: +3.52 pp [+2.80,+4.24]`), `180K` sits at the exact boundary (`+1.51 pp [+0.77,+2.26]`), and `540K` flips to Generalist-dominated (`-0.65 pp [-1.35,+0.04]`).
   - **Protocol U** (`5,000` single unknown-domain images, superclasses `0..9` vs `10..19`, NO domain tag): **`0/4`** tiers pass. Hard `51`-way `Spec_U` (`50+OOD`) loses to compute-matched `100`-way `Gen_U` **even before collisions** (`-0.76` to `-1.45 pp`), yielding negative margins **`-2.22, -2.68, -3.67, -3.99 pp`** (`95%` CIs strictly `< 0`). Because CIFAR-100 superclasses `0..9` vs `10..19` are visually interleaved (`carnivores` vs `omnivores/medium mammals`, `flowers` vs `trees`, `insects` vs `non-insect invertebrates`), `Spec_U` pays an OOD domain-routing & representation tax that exceeds its 50-vs-100 specialization gain. This triggers the verbatim `S2` kill gate.
3. **Diagnostic `S3` Showdown Across 3 Correlated Multicast Channels (`POST_KILL_DIAGNOSTIC_ONLY`)**:
   - Under **Channel 1** (exact-2-of-4 contention) and **Channel 2** (exact-2-of-4 **positive-correlation** 3-regime cyclic beam `0.80/0.10/0.10`), causal adaptation at `H=16` in Protocol M (`60K`) achieves **`50.36%`** (Ch1) and **`50.70%`** (Ch2), beating Best Fixed Specialist by **`+4.02 pp`** (Ch1) and **`+5.77 pp`** (Ch2), beating Strongest `Gen` by **`+3.25 pp`** (Ch1) and **`+3.59 pp`** (Ch2), and crushing equal-compute nonlinear **`ParM`** (`36.22%` / `37.32%`) by **`+14.14 pp` / `+13.38 pp`**. Non-parametric empirical plug-in (`Causal_Emp16`) matches Causal Bayes within `0.10–0.42 pp`, Marginal/Count-Only fails completely, and the Shuffled-History Placebo removes **`92.5%–108.0%`** of adaptive gain across all 4 tiers in Ch1 & Ch2.
   - Under **Channel 3** (variable-$|S|$ Gaussian-copula $\rho_{\text{intra}} = +0.70$, $\mathbb{E}[|S|] = 2.0$), `|S| = 1` occurs `18.9%` of the time, where `Gen` covers both domains while a single hard specialist covers only one; thus `Gen` beats hard `Spec` across all 4 tiers (`-0.96` to `-5.20 pp`), though causal adaptation still beats Fixed (`+1.29` to `+2.35 pp`) and `ParM` (`+6.13` to `+7.04 pp`).
4. **Diagnostic `S4` Theorem 3 Soft Specialization & Protocol Cost Phase Boundary (`POST_KILL_DIAGNOSTIC_ONLY`)**:
   - Under strict equal training epochs (`11 + 3 = 14` total epochs), `Soft_Adapt(α*)` beats `Gen` across **all 4 tiers in both protocols** (`+0.99 to +1.71 pp` in Protocol U where hard `Spec_U` lost by `-2.2` to `-4.0 pp`), empirically confirming the Theorem 3 positive derivative $\left.\frac{dU}{d\alpha}\right|_{\alpha=0.5} > 0$. However, `Soft_Fixed` already captures most of the shared-backbone diversity benefit, leaving `Soft_Adapt - Soft_Fixed = +0.13 to +0.47 pp` (statistically positive in 7/8 Ch1+Ch2 Protocol-U cells, but below the `+1.0 pp` bar).
   - Zero-RTT causal assignment closes **`63.6%`** (Ch1), **`70.0%`** (Ch2), and **`56.2%`** (Ch3) of the total 1-RTT 2-bit post-reception ACK gain at **0 RTT latency**, with exact residual latency breakeven $\lambda_{\text{RTT}}^* = 2.04\text{–}3.09\text{ pp/RTT}$ (Protocol M Ch1/Ch2).
5. **Diagnostic `S5` Pretrained `DINOv2-wReg-B` Single-Forward-Pass Equal-Token Check (`POST_KILL_DIAGNOSTIC_ONLY`)**:
   - On `N_DEV = 128` unlocked `COCO2017 val2017` two-object images (probes fit strictly on `960` `train2017` crops with distribution-matched packed-pair forward passes, hyperparameters/$\alpha^*$ selected strictly on `N_FIT = 32`), at **exact `0.00%` ViT MACs difference**:
     - **`N_tok = 64`** (`5.98 G` MACs): `Spec` (`62.50%`) vs packed `Gen` (`48.05%`) gives $\Delta_{\text{spec-gen}} = +14.45\text{ pp}$ vs $\Delta_{\text{crit}} = 3.06\text{ pp}$ -> Ch1 **`+11.39 pp [+6.45, +16.39]`** over `Gen` and **`+5.36 pp`** over Fixed (`sign_agreement = True`). `Soft(α*=0.75)` beats `Gen` by **`+7.99 pp`** and `Soft_Fixed` by **`+2.43 pp`** (`α=0.875`: `+3.49 pp` over `Soft_Fixed`).
     - **`N_tok = 256`** (`23.54 G` MACs): `Spec` (`66.41%`) vs packed `Gen` (`47.27%`) gives Ch1 **`+15.88 pp [+10.79, +21.10]`** over `Gen` and **`+5.70 pp`** over Fixed (`sign_agreement = True`). Cross-object self-attention interference inside a single ViT pass strongly penalizes packing two unrelated objects together even at 256 tokens.

---

## Stage `S1`: Provenance, Exact Compute Parity & Null Controls (`PASS`, `21.64 s`)

- **Dataset Integrity (`CIFAR-100`)**: Archive MD5 `eb9058c3a382ffc7106e4002c42a8d85` and SHA-256 `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7` verified verbatim against `rounds/R26/manifests/cifar100_r26_manifest.json`. Deterministic stratified SHA-256 splits: `45,000 TRAIN / 5,000 CAL / 5,000 DEV-EVAL / 5,000 RESERVED-CONFIRM` (0 index overlaps; 0 pixel-SHA256 overlaps in `TRAIN∩CAL` and `CAL∩DEV`; `2` native official CIFAR-100 exact pixel duplicates between `TRAIN` and `DEV-EVAL`, documented honestly without filtering `DEV-EVAL`).
- **Live PyTorch Hook Compute Parity** (`compute_parity_table.csv`): Across all `36` `(tier × model)` configurations (`Spec_M`, `Gen_split`, `Gen_shared`, `ParM_M`, `Soft_M_shared`, `Spec_U`, `Gen_U`, `ParM_U`, `Soft_U` across `20K, 60K, 180K, 540K`):
  - **Max parameter discrepancy**: **`1.5267%`** (`<= 2.0%` PASS)
  - **Max forward-pass MACs discrepancy**: **`1.7510%`** (`<= 2.0%` PASS)
- **Theorem 1 Linear-MDS Null Control**: FP64 PCA-128 linear ridge classifiers with Vandermonde MDS workers `(W_A, W_B, W_A+W_B, W_A+2W_B)` yield **`max_abs_err = 8.33e-17`** (`<= 1e-6` PASS) and identical `20.6400%` accuracy across all 6 pairs (**`0.0000 pp`** Regime X vs Y gap).
- **Exact Channel MI & Multinomial Bayes**:
  - `CH1_contention`, `CH2_posbeam3`, `CH3_copula_varS`: `max_worker_marginal_err = 0.0`, `max I(I_i; Regime) = 0.0`, `I(|S|; Regime) <= 7.62e-17`, `E[|S|] = 2.0`.
  - Exact Channel-1 Bayes accuracy (float vs exact rational `Fraction`, `abs_err <= 8.88e-16`): `H=4: 84.2147%`, `H=8: 92.5413%`, `H=16: 98.0144%`.

---

## Stage `S2`: 3-Seed Capacity Sweep & Phase Boundary (`KILL_STOP-S2_GENERALIST_DOMINATED`, `374.07 s`)

Table 1 reports 3-seed means (`2601, 2602, 2603`) on `DEV-EVAL` with paired image-clustered bootstrap (`B = 10,000`, seed `26001`) 95% CIs (`s2_capacity_sweep.csv`):

| Protocol | Tier | `Spec` $a_1$ (%) | Coll. Pair (%) | `Gen` Primary (%) | `Gen` Strongest (%) | $\Delta_{\text{spec-gen}}$ (Strong, pp) | $\Delta_{\text{crit}}$ (pp) | Margin vs Strongest (pp) | 95% CI (pp) | Clears Gate? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Protocol M** | `20K` | 42.87 | 22.44 | 36.32 | 38.01 | +4.86 | 2.04 | **+2.82** | `[+2.06, +3.57]` | **YES** (`3/3` seeds `> +1.5`) |
| **Protocol M** | `60K` | 53.19 | 27.59 | 47.11 | 47.11 | +6.08 | 2.56 | **+3.52** | `[+2.80, +4.24]` | **YES** (`3/3` seeds `> +1.5`) |
| **Protocol M** | `180K` | 59.20 | 30.60 | 54.00 | 54.83 | +4.37 | 2.86 | **+1.51** | `[+0.77, +2.26]` | Boundary (`+2.34` vs Split, `2/3` vs Strong) |
| **Protocol M** | `540K` | 63.73 | 32.87 | 60.84 | 61.30 | +2.43 | 3.09 | **-0.65** | `[-1.35, +0.04]` | **NO** (Generalist phase) |
| **Protocol U** | `20K` | 34.22 | 20.25 | 35.04 | 35.04 | -0.82 | 1.40 | **-2.22** | `[-2.93, -1.48]` | **NO** |
| **Protocol U** | `60K` | 45.05 | 25.80 | 45.81 | 45.81 | -0.76 | 1.92 | **-2.68** | `[-3.45, -1.92]` | **NO** |
| **Protocol U** | `180K` | 51.35 | 28.80 | 52.77 | 52.77 | -1.41 | 2.26 | **-3.67** | `[-4.38, -2.94]` | **NO** |
| **Protocol U** | `540K` | 56.97 | 31.58 | 58.42 | 58.42 | -1.45 | 2.54 | **-3.99** | `[-4.68, -3.29]` | **NO** |

- **Gate Evaluation**: Protocol M passes (`3/4` vs `Gen_split`, `2/4` vs `Strongest Gen`); Protocol U fails (`0/4` vs required `>= 1/4`) -> strict verdict **`KILL_STOP-S2_GENERALIST_DOMINATED`**. Because cumulative elapsed was `374.07 s < 500 s`, `S3–S5` were executed as `POST_KILL_DIAGNOSTIC_ONLY`.
- **Diverse-Seed 2-Model Ensemble Sensitivity**: Even when 2 surviving `Gen` workers run distinct seeds (`g_2^{\text{ens}}`), Protocol M `60K` (`a_1=53.19%, a_2^{\text{ens}}=55.13%` vs `g_2^{\text{ens}}=49.31%`) still yields `+1.42 pp` in favor of adapted specialists (`+0.93 pp` at `20K`), while `180K` (`-0.31 pp`) and `540K` (`-2.27 pp`) shift earlier to `Gen`.

---

## Stage `S3` (`POST_KILL_DIAGNOSTIC_ONLY`, `491.31 s`): 3-Channel Showdown (`H = 16`, Protocol M Highlights)

Full `72`-row table across `H ∈ {4, 8, 16}` and both protocols is in `s3_channel_showdown.csv`. Key `H = 16` Protocol M results:

| Channel | Tier | Oracle | Causal Bayes | Causal Emp16 | Best Fixed | Marg/Cnt Only | Shuffled (`Rem%`) | Strongest `Gen` | `ParM` | `Hybrid-ABGG` | $\Delta$ vs Fixed | $\Delta$ vs GenS | $\Delta$ vs ParM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CH1 (Contention)** | `20K` | 40.75 | **40.54** | 40.34 | 37.22 | 37.07 | 37.44 (`93.5%`) | 38.01 | 28.39 | 40.50 | **+3.32** | **+2.52** | **+12.14** |
| **CH1 (Contention)** | `60K` | 50.58 | **50.36** | 49.94 | 46.34 | 45.95 | 46.52 (`95.6%`) | 47.11 | 36.22 | 50.07 | **+4.02** | **+3.25** | **+14.14** |
| **CH1 (Contention)** | `180K` | 56.37 | **56.10** | 55.59 | 51.28 | 51.14 | 51.59 (`93.6%`) | 54.83 | 41.75 | 57.19 | **+4.82** | **+1.27** | **+14.35** |
| **CH1 (Contention)** | `540K` | 60.60 | 60.35 | 59.90 | 55.14 | 54.88 | 55.53 (`92.5%`) | **61.39** | 45.77 | 62.57 | **+5.21** | -1.04 | **+14.58** |
| **CH2 (Pos-Beam 3)** | `20K` | 40.89 | **40.98** | 40.86 | 35.96 | 38.36 | 36.16 (`96.1%`) | 38.01 | 29.01 | 40.53 | **+5.02** | **+2.97** | **+11.97** |
| **CH2 (Pos-Beam 3)** | `60K` | 50.74 | **50.70** | 50.60 | 44.93 | 47.37 | 44.47 (`108.0%`) | 47.11 | 37.32 | 50.02 | **+5.77** | **+3.59** | **+13.38** |
| **CH2 (Pos-Beam 3)** | `180K` | 56.42 | **56.41** | 56.21 | 49.74 | 52.98 | 49.56 (`102.6%`) | 54.83 | 42.17 | 57.05 | **+6.67** | **+1.57** | **+14.24** |
| **CH2 (Pos-Beam 3)** | `540K` | 60.91 | 60.75 | 60.54 | 53.60 | 57.02 | 53.41 (`102.6%`) | **61.39** | 46.57 | 62.67 | **+7.15** | -0.63 | **+14.19** |
| **CH3 (Copula Var-|S|)** | `60K` | 39.52 | 39.40 | 39.33 | 37.64 | 38.37 | 37.86 (`87.7%`) | **40.71** | 32.57 | 40.97 | **+1.76** | -1.31 | **+6.83** |

- **Causal Convergence (`60K` Protocol M)**:
  - CH1: `Bayes` rises `49.36% (H=4) -> 49.61% (H=8) -> 50.36% (H=16)`; `Emp16` rises `46.54% -> 48.33% -> 49.94%`.
  - CH2: `Bayes` is already near-oracle at `H=4` (`50.62%` vs `50.68%` oracle!) because `0.80` dominant beam correlation identifies cleanly in 4 slots; `Emp16` rises `48.52% -> 50.21% -> 50.60%`.

---

## Stage `S4` (`POST_KILL_DIAGNOSTIC_ONLY`, `676.61 s`): Soft Asymmetric Specialists & Protocol Cost Phase Boundary

Full `144`-row sweep is in `s4_soft_and_protocol.csv`. Key `CAL`-selected $\alpha^*$ results on `CH1` & `CH2`:

| Channel | Protocol | Tier | `CAL` $\alpha^*$ | `Soft_Adapt` (%) | `Soft_Fixed` (%) | `Gen` (%) | $\Delta$ vs `Gen` (pp) | $\Delta$ vs `max(Gen,Fix)` (pp) | 95% CI vs `max` | $\lambda_{\text{RTT}}^*$ (pp) | 0-RTT ACK Gap Closed | Soft-AWGN $p_{\min}^*$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CH1** | Protocol M | `20K` | 0.85 | 39.29 | 39.15 | 38.01 | **+1.28** | +0.14 | `[-0.06, +0.33]` | 2.04 | 63.6% | +0.238 |
| **CH1** | Protocol M | `60K` | 0.92 | 46.54 | 46.27 | 45.65 | **+0.89** | **+0.27** | `[+0.03, +0.51]` | 2.56 | 63.6% | +0.294 |
| **CH1** | Protocol M | `180K` | 0.85 | 55.96 | 55.64 | 54.83 | **+1.13** | **+0.32** | `[+0.13, +0.52]` | 2.86 | 63.6% | +0.153 |
| **CH1** | Protocol M | `540K` | 0.75 | 62.02 | 61.97 | 61.30 | **+0.72** | +0.05 | `[-0.15, +0.24]` | 3.09 | 63.6% | +0.079 |
| **CH1** | Protocol U | `20K` | 0.92 | 36.57 | 36.25 | 35.04 | **+1.53** | **+0.32** | `[+0.04, +0.60]` | 1.40 | 63.6% | -0.059 |
| **CH1** | Protocol U | `60K` | 0.92 | 47.35 | 47.22 | 45.81 | **+1.55** | +0.13 | `[-0.12, +0.39]` | 1.92 | 63.6% | -0.040 |
| **CH1** | Protocol U | `180K` | 0.92 | 53.82 | 53.51 | 52.77 | **+1.05** | **+0.31** | `[+0.03, +0.60]` | 2.26 | 63.6% | -0.063 |
| **CH1** | Protocol U | `540K` | 0.85 | 59.41 | 59.13 | 58.42 | **+0.99** | **+0.27** | `[+0.07, +0.48]` | 2.54 | 63.6% | -0.057 |
| **CH2** | Protocol U | `20K` | 0.92 | 36.75 | 36.30 | 35.04 | **+1.71** | **+0.45** | `[+0.17, +0.73]` | 1.40 | 70.0% | -0.059 |
| **CH2** | Protocol U | `180K` | 0.92 | 53.89 | 53.41 | 52.77 | **+1.12** | **+0.47** | `[+0.18, +0.77]` | 2.26 | 70.0% | -0.063 |

- **Honest Assessment**: Theorem 3's sign holds universally (`Soft_Adapt > Gen` in 24/24 channel×protocol×tier cells, rescuing Protocol U by `+1.0` to `+1.7 pp` over `Gen_U` where hard `Spec_U` lost by `-2.2` to `-4.0 pp`), and `Soft_Adapt > Soft_Fixed` is statistically significant across Ch2 U (`+0.42` to `+0.47 pp`), though smaller than `+1.0 pp` because 3-epoch asymmetric fine-tuning preserves high secondary-domain accuracy even under fixed assignment.

---

## Stage `S5` (`POST_KILL_DIAGNOSTIC_ONLY`, `768.90 s`): Frozen `DINOv2-wReg-B` Single-Forward-Pass Equal-Token Check on `COCO2017`

Zero-leakage evaluation on `N_DEV = 128` unlocked `COCO2017 val2017` two-object images (`960` `train2017` single-object crops for distribution-matched packed-pair linear probes, `N_FIT = 32` for regularization/fusion/$\alpha^*$ selection, `0/128` reserved COCO confirmation filenames, `0/3,057` historical IDs; `s5_dinov2_coco_tokens.csv`):

| Budget $N_{\text{tok}}$ | Exact ViT MACs (`0.00%` diff) | $\alpha$ | Tokens (A+B) | Pair Acc (%) | Coll Acc (%) | Ch1 Adapt (%) | Ch1 Fixed (%) | Ch2 Fixed (%) | $\Delta$ Ch1 vs `Gen` (pp) | 95% CI vs `Gen` | $\Delta$ Ch1 vs Fixed (pp) | Sign Match |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`64`** | 5,977,147,392 | `0.500` (`Gen`) | `32+32` | 48.05 | 47.85 | 48.03 | 47.99 | 47.98 | -0.02 | `[-0.23, +0.18]` | +0.03 | YES |
| **`64`** | 5,977,147,392 | `0.750` (`Soft*`) | `48+16` | 57.42 | 43.55 | 56.04 | 53.61 | 52.80 | **+7.99** | `[+3.52, +12.60]` | **+2.43** | YES |
| **`64`** | 5,977,147,392 | `0.875` (`Soft`) | `56+8` | 58.98 | 39.06 | 56.99 | 53.51 | 52.34 | **+8.95** | `[+4.39, +13.54]` | **+3.49** | YES |
| **`64`** | 5,977,147,392 | `1.000` (`Spec`) | `64+0` | **62.50** | 31.88 | **59.44** | 54.08 | 52.29 | **+11.39** | `[+6.45, +16.39]` | **+5.36** | **YES** |
| **`256`** | 23,539,156,992 | `0.500` (`Gen`) | `128+128` | 47.27 | 49.02 | 47.44 | 47.75 | 47.85 | +0.18 | `[+0.00, +0.35]` | -0.31 | YES |
| **`256`** | 23,539,156,992 | `0.750` (`Soft*`) | `192+64` | 58.98 | 50.20 | 58.11 | 56.57 | 56.05 | **+10.84** | `[+6.68, +15.23]` | **+1.54** | YES |
| **`256`** | 23,539,156,992 | `0.875` (`Soft`) | `224+32` | 64.45 | 43.16 | 62.32 | 58.60 | 57.36 | **+15.06** | `[+10.10, +20.08]` | **+3.73** | YES |
| **`256`** | 23,539,156,992 | `1.000` (`Spec`) | `256+0` | **66.41** | 33.83 | **63.15** | 57.45 | 55.55 | **+15.88** | `[+10.79, +21.10]` | **+5.70** | **YES** |

---

## Compute Charge Ledger (`compute_charge.jsonl`)

| Stage | Wall (s) | CPU (s) | GPU (s) | Peak VRAM (GiB) | Cumulative Wall (s) | Cap (s) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `S1` | 8.48 | 7.64 | 0.60 | 8.91 | 21.64 | 120.0 | `PASS` |
| `S2` | 352.43 | 351.11 | 351.80 | 8.91 | 374.07 | 420.0 | `KILL_STOP-S2_GENERALIST_DOMINATED` |
| `S3` | 117.24 | 117.04 | 111.90 | 8.91 | 491.31 | 580.0 | `POST_KILL_DIAGNOSTIC_ONLY` |
| `S4` | 185.30 | 185.04 | 182.05 | 8.91 | 676.61 | 700.0 | `POST_KILL_DIAGNOSTIC_ONLY` |
| `S5` | 92.28 | 49.35 | 23.89 | 8.91 | 768.90 | 840.0 | `POST_KILL_DIAGNOSTIC_ONLY` |
| **TOTAL** | **768.90** | **712.36** | **670.25** | **8.91** | **768.90 (`12.82 GPU-min`)** | **840.0 (`14.0 GPU-min`)** | **`KILL_STOP-S2_GENERALIST_DOMINATED`** |

---

## Scientific Takeaway & Next-Round Implications

The experiment succeeded in mapping the **exact physical boundary** of Bayesian-team specialist assignment without cherry-picking:
- **Where it genuinely works (strong positive regime)**: Multi-input / multi-object tasks (`Protocol M` CIFAR-100 tight-to-medium capacity `20K–180K`, and real pretrained `DINOv2-wReg-B` equal-token two-object classification on `COCO2017` at both `64` and `256` tokens) under correlated multicast (including **positive-correlation** 3-regime beams), where splitting a single forward pass or budget across two distinct inputs/objects causes severe capacity or self-attention interference (`+2.8` to `+15.9 pp` over `Gen`, `+12` to `+14.6 pp` over nonlinear `ParM`, `+3.3` to `+7.2 pp` over Fixed).
- **Where it genuinely fails (hard kill boundary)**: (1) Single-input unknown-domain tasks whose domain partition is visually interleaved (`Protocol U` CIFAR-100 `0..9` vs `10..19` with no domain tag -> OOD routing tax kills hard specialization `0/4` tiers, though Theorem 3 soft specialization still beats `Gen` by `+1.0–1.7 pp`), (2) high-capacity single-task ResNets (`540K` Protocol M -> `-0.65 pp`), and (3) variable-$|S|$ channels with frequent `|S| = 1` single-survivor realizations (`Channel 3` -> `Gen` wins on coverage).

All deliverables (`< 4 MB` each) are SHA-256 audited in `sha256_ledger.json`, with unit-level scores exported in `per_sample_eval.csv.gz` for independent audit.
