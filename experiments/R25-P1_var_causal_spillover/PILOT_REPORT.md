# Round 25 · Slot #1 (`R25-P1` / `Blind-1`) Pilot Report

- **Final Verdict**: **`KILL_STOP-S2_SUBTHRESHOLD_MIXED`**
- **S2 Mechanism Regime**: `KILL_STOP-S2_SUBTHRESHOLD_MIXED`
- **Post-Kill Diagnostic Mode (`S3–S5`)**: `POST_KILL_DIAGNOSTIC_ONLY` (S5 diagnostic outcome: `DIAG_S5_SOFT_BEATS_RS`)
- **Compute Charge**: `421.49 s` (`7.025` wall-charged GPU-min / `12.0` cap), GPU kernel `338.91 s`, peak VRAM `32.26 GiB` on `NVIDIA A800-SXM4-80GB` (`CUDA_VISIBLE_DEVICES=1`).
- **Holdout & Data Hygiene**: `0/18` locked confirmation holdouts opened, `0/128` reserved COCO confirmation filenames touched, `0/3057` historical COCO IDs overlapped; `N_FIT=16`, `N_DEV=64` disjoint large-box COCO val2017 photographs.

## Stage S1 — Parity, Isolation, Law-19 Clean Grounding & Positive Control
- **Native `VAR-d16` / `VQ-VAE` Parity**: `max_abs_diff(logits_k6) = 2.74e-05`, `max_abs_diff(fine_logp) = 6.48e-05`, `max_abs_diff(RGB) = 0.00e+00`, `cross_arm_isolation_diff = 0.00e+00`, `label = 1000` (`0` class bits).
- **Law-19 Clean Grounding (`Qwen2-VL-2B-Instruct`, 4-way forced choice on `64` `B_untouched` crops)**: `Clean-GT = 96.88%` (`62/64`, gate `>= 85%`), `Clean-AR (k=6, T=0) = 79.69%` (`51/64`, gate `>= 75%`) -> **`PASS`**.
- **Positive Control (`Sub-Antipodal` at `p_0`, `T=0`)**: `B_hit` DINOv2 drop vs `Clean-AR` = `0.4274` (gate `>= 0.05`), `B_hit` scale-7 NLL Δ = `0.1751` nats/tok, `B_hit` all-fine NLL Δ = `0.2797` nats/tok (gate `>= 0.15`) -> **`PASS`**.

## Stage S2 — 2×2 Causal Decomposition & Tri-Way `H1 / H2 / H3` Classification
- **Primary (`T=0`) Verdict**: **`KILL_STOP-S2_SUBTHRESHOLD_MIXED`** | **2-Seed Stochastic (`2501, 2502`) Verdict**: **`KILL_STOP-S2_SUBTHRESHOLD_MIXED`**

### Mode: `T0` (`H1=0/3`, `H2=0/3`, `H3=0/3`)

| Sub Type | `B_unt` LPIPS Free / Rend / Hist (vs Clean-AR) | Excess `B_unt` LPIPS [95% CI] (AR%) | Excess `B_unt` DINO Drop [95% CI] | Distant s7 KL / ΔNLL (nats) | Qwen Acc Car/Free/Rend (%) & ΔLO | Global `||Δf_tot||² / ||Δf_k||² / ||Δf_AR||²` | `⟨Δf_k,Δf_AR⟩ < 0` (cos) |
|---|---|---|---|---|---|---|---|
| `Sub-Top2-VAR` | `0.1606` / `0.0001` / `0.1606` | `+0.1605` [`+0.1441`, `+0.1774`] (`100.0%`, `64/64`) | `+0.2688` [`+0.2456`, `+0.2933`] (`64/64`) | `0.0010` / `-0.0034` | `79.7/78.1/79.7` (`+0.141`) | `2036.6` / `10.5` / `2033.1` | `57/64` (`-0.024`) |
| `Sub-Cosine-NN` | `0.1599` / `0.0000` / `0.1599` | `+0.1598` [`+0.1442`, `+0.1756`] (`100.0%`, `64/64`) | `+0.2705` [`+0.2436`, `+0.2989`] (`64/64`) | `0.0007` / `-0.0003` | `79.7/89.1/79.7` (`+0.066`) | `1946.4` / `5.3` / `1944.0` | `56/64` (`-0.014`) |
| `Sub-1Bit-Flip` | `0.1681` / `0.0001` / `0.1680` | `+0.1680` [`+0.1511`, `+0.1849`] (`99.9%`, `64/64`) | `+0.2856` [`+0.2591`, `+0.3135`] (`64/64`) | `0.0013` / `+0.0005` | `79.7/84.4/81.2` (`-0.121`) | `2086.1` / `11.8` / `2078.4` | `43/64` (`-0.012`) |

**Full-Image Reconstruction Error (`vs Clean-GT` & `vs Clean-AR`)**:
- `Sub-Top2-VAR`: Full LPIPS vs GT `Free=0.3676` vs `Rend=0.3671` (Δ=`+0.0005` [`-0.0020`, `+0.0031`]); Full LPIPS vs Clean-AR `Free=0.1647` vs `Rend=0.0026` (Δ=`+0.1621`); `||Δf_tot||² - ||Δf_k||² = +2026.09` [`+1958.78`, `+2091.78`].
- `Sub-Cosine-NN`: Full LPIPS vs GT `Free=0.3663` vs `Rend=0.3667` (Δ=`-0.0004` [`-0.0026`, `+0.0020`]); Full LPIPS vs Clean-AR `Free=0.1547` vs `Rend=0.0013` (Δ=`+0.1534`); `||Δf_tot||² - ||Δf_k||² = +1941.12` [`+1882.23`, `+2000.32`].
- `Sub-1Bit-Flip`: Full LPIPS vs GT `Free=0.3680` vs `Rend=0.3669` (Δ=`+0.0011` [`-0.0020`, `+0.0042`]); Full LPIPS vs Clean-AR `Free=0.1735` vs `Rend=0.0029` (Δ=`+0.1706`); `||Δf_tot||² - ||Δf_k||² = +2074.28` [`+2002.97`, `+2144.12`].

### Mode: `stoch_2seed` (`H1=0/3`, `H2=0/3`, `H3=0/3`)

| Sub Type | `B_unt` LPIPS Free / Rend / Hist (vs Clean-AR) | Excess `B_unt` LPIPS [95% CI] (AR%) | Excess `B_unt` DINO Drop [95% CI] | Distant s7 KL / ΔNLL (nats) | Qwen Acc Car/Free/Rend (%) & ΔLO | Global `||Δf_tot||² / ||Δf_k||² / ||Δf_AR||²` | `⟨Δf_k,Δf_AR⟩ < 0` (cos) |
|---|---|---|---|---|---|---|---|
| `Sub-Top2-VAR` | `0.2041` / `0.0002` / `0.2040` | `+0.2039` [`+0.1894`, `+0.2189`] (`99.9%`, `64/64`) | `+0.3253` [`+0.3051`, `+0.3465`] (`64/64`) | `0.0010` / `-0.0034` | `75.0/78.9/76.6` (`-0.124`) | `1883.3` / `10.5` / `1876.8` | `52/64` (`-0.014`) |
| `Sub-Cosine-NN` | `0.1890` / `0.0001` / `0.1890` | `+0.1889` [`+0.1736`, `+0.2046`] (`100.0%`, `64/64`) | `+0.3104` [`+0.2888`, `+0.3330`] (`64/64`) | `0.0007` / `-0.0003` | `75.0/76.6/78.1` (`-0.066`) | `1713.1` / `5.3` / `1709.7` | `49/64` (`-0.010`) |
| `Sub-1Bit-Flip` | `0.2018` / `0.0002` / `0.2018` | `+0.2016` [`+0.1859`, `+0.2175`] (`99.9%`, `64/64`) | `+0.3148` [`+0.2939`, `+0.3365`] (`64/64`) | `0.0013` / `+0.0005` | `75.0/76.6/77.3` (`+0.035`) | `1891.0` / `11.8` / `1882.8` | `46/64` (`-0.012`) |

**Full-Image Reconstruction Error (`vs Clean-GT` & `vs Clean-AR`)**:
- `Sub-Top2-VAR`: Full LPIPS vs GT `Free=0.3785` vs `Rend=0.3785` (Δ=`-0.0001` [`-0.0019`, `+0.0017`]); Full LPIPS vs Clean-AR `Free=0.2091` vs `Rend=0.0044` (Δ=`+0.2047`); `||Δf_tot||² - ||Δf_k||² = +1872.79` [`+1818.26`, `+1927.08`].
- `Sub-Cosine-NN`: Full LPIPS vs GT `Free=0.3780` vs `Rend=0.3782` (Δ=`-0.0002` [`-0.0021`, `+0.0016`]); Full LPIPS vs Clean-AR `Free=0.1938` vs `Rend=0.0023` (Δ=`+0.1916`); `||Δf_tot||² - ||Δf_k||² = +1707.83` [`+1650.89`, `+1765.07`].
- `Sub-1Bit-Flip`: Full LPIPS vs GT `Free=0.3799` vs `Rend=0.3790` (Δ=`+0.0009` [`-0.0012`, `+0.0030`]); Full LPIPS vs Clean-AR `Free=0.2095` vs `Rend=0.0048` (Δ=`+0.2047`); `||Δf_tot||² - ||Δf_k||² = +1879.20` [`+1818.03`, `+1939.12`].

### Compact Scale `k = 4` Sensitivity Diagnostic (`DEV[:16]`, `T = 0`)
| Sub Type | `B_unt` LPIPS Free / Rend | Excess LPIPS (AR%) | Excess DINO Drop | s5 `B_unt` KL (nats) | Global `||Δf_tot||² / ||Δf_k||² / ||Δf_AR||²` | `⟨Δf_k,Δf_AR⟩ < 0` (cos) |
|---|---|---|---|---|---|---|
| `Sub-Top2-VAR` | `0.2681` / `0.0006` | `+0.2675` (`99.8%`) | `+0.4319` | `0.0177` | `2891.7` / `22.1` / `2878.3` | `13/16` (`-0.021`) |
| `Sub-Cosine-NN` | `0.2793` / `0.0003` | `+0.2790` (`99.9%`) | `+0.3999` | `0.0083` | `2761.6` / `8.7` / `2758.1` | `13/16` (`-0.017`) |
| `Sub-1Bit-Flip` | `0.2836` / `0.0007` | `+0.2830` (`99.8%`) | `+0.4284` | `0.0217` | `2923.7` / `22.8` / `2910.6` | `14/16` (`-0.019`) |

## Stage S3 — Substitution vs Zero-Bit Erasure Asymmetry (`POST_KILL_DIAGNOSTIC_ONLY`)
- **S3 Gate (`T=0`)**: **`FAIL`** | **2-Seed Stochastic**: **`FAIL`**

| Arm (`T=0`) | Full LPIPS (GT) | `B_unt` LPIPS (GT) | `B_unt` LPIPS (Clean-AR) | Full DINO (GT) | `B_unt` DINO (GT) | PSNR (dB) | Qwen Acc (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Sub-Top2-VAR` | `0.3676` | `0.3968` | `0.1606` | `0.4822` | `0.4232` | `14.44` | `78.12` |
| `Sub-Cosine-NN` | `0.3663` | `0.3964` | `0.1599` | `0.5012` | `0.4105` | `14.44` | `89.06` |
| `Sub-1Bit-Flip` | `0.3680` | `0.3964` | `0.1681` | `0.4900` | `0.4290` | `14.39` | `84.38` |
| `Erase-ZeroRes` | `0.3683` | `0.3991` | `0.1660` | `0.5066` | `0.4315` | `14.45` | `79.69` |
| `Erase-PriorMAP` | `0.3674` | `0.3968` | `0.1585` | `0.4827` | `0.4242` | `14.43` | `78.12` |
| `Erase-PriorMean` | `0.3691` | `0.4002` | `0.1622` | `0.4982` | `0.4119` | `14.46` | `82.81` |

- **`PriorMean_vs_Sub-Cosine-NN`**: `B_unt` LPIPS gain vs GT = `-0.0038` [`-0.0091`, `+0.0014`] (`28/64`), vs Clean-AR = `-0.0024` (`30/64`); `B_unt` DINO gain vs GT = `+0.0015` (`31/64`); Full LPIPS gain vs GT = `-0.0027` (`24/64`).
- **`PriorMean_vs_Sub-1Bit-Flip`**: `B_unt` LPIPS gain vs GT = `-0.0038` [`-0.0094`, `+0.0017`] (`28/64`), vs Clean-AR = `+0.0059` (`38/64`); `B_unt` DINO gain vs GT = `-0.0170` (`20/64`); Full LPIPS gain vs GT = `-0.0011` (`33/64`).
- **`PriorMean_vs_Sub-Top2-VAR`**: `B_unt` LPIPS gain vs GT = `-0.0034` [`-0.0092`, `+0.0024`] (`32/64`), vs Clean-AR = `-0.0016` (`35/64`); `B_unt` DINO gain vs GT = `-0.0112` (`27/64`); Full LPIPS gain vs GT = `-0.0015` (`29/64`).
- **`PriorMean_vs_Erase-ZeroRes_full_lpips_gt_gain`**: `-0.0008` [`-0.0032`, `+0.0017`] (`30/64`).

## Stages S4 & S5 — Real Soft-Input Receivers vs Equal-Bit (`432`-bit) Law-1 Coding Showdown (`POST_KILL_DIAGNOSTIC_ONLY`)
- **S5 Gate Result**: `best_soft_receiver = Soft-LLR-Erase-Mean`, `snr_pass_counts = {'Joint-Bayes-MMSE': 1, 'Soft-LLR-Erase-Mean': 2, 'Joint-Bayes-MAP': 2}`, **`s5_gate_pass = True`**

### SNR Point `err_1.0`: `E_b/N_0 = 5.83 dB` (FIT err `1.00` tok, DEV err `1.14` tok/36, fitted `τ = 0.7`, `RS(36,32)` ok=`90.1%`, `RS(36,30)` ok=`97.4%`)

| Receiver (`432` bits) | Full LPIPS (GT) | `B_unt` LPIPS (GT) | Full DINO (GT) | `B_unt` DINO (GT) | PSNR (dB) | Qwen Acc (%) |
|---|---:|---:|---:|---:|---:|---:|
| `Hard-Channel` | `0.3698` | `0.4015` | `0.5003` | `0.4105` | `14.36` | `80.73` |
| `Soft-LLR-Erase-Mean` | `0.3704` | `0.4001` | `0.4974` | `0.4173` | `14.37` | `80.21` |
| `Joint-Bayes-MAP` | `0.3679` | `0.3982` | `0.4969` | `0.4097` | `14.41` | `79.17` |
| `Joint-Bayes-MMSE` | `0.3677` | `0.3982` | `0.4983` | `0.4178` | `14.42` | `83.85` |
| `Equal-Bit-CRC4` | `0.3850` | `0.4112` | `0.4642` | `0.4167` | `14.34` | `76.04` |
| `Equal-Bit-RS36_32` | `0.3806` | `0.4104` | `0.4687` | `0.3972` | `14.33` | `75.00` |
| `Equal-Bit-RS36_30` | `0.3772` | `0.4073` | `0.4887` | `0.4226` | `14.38` | `80.21` |
| `Equal-Bit-RS36_32_SoftFallback` | `0.3726` | `0.4037` | `0.4918` | `0.4110` | `14.38` | `75.52` |

- **`Joint-Bayes-MMSE_vs_Equal-Bit-CRC4`**: Full LPIPS gain = `+0.0173` [`+0.0133`, `+0.0214`] (`55/64`), Full DINO gain = `+0.0341` [`+0.0152`, `+0.0542`] (`39/64`), Qwen Δacc = `+7.81 pp`.
- **`Joint-Bayes-MMSE_vs_Equal-Bit-RS36_32`**: Full LPIPS gain = `+0.0130` [`+0.0077`, `+0.0188`] (`43/64`), Full DINO gain = `+0.0296` [`+0.0086`, `+0.0508`] (`39/64`), Qwen Δacc = `+8.85 pp`.
- **`Joint-Bayes-MMSE_vs_Equal-Bit-RS36_30`**: Full LPIPS gain = `+0.0095` [`+0.0045`, `+0.0152`] (`42/64`), Full DINO gain = `+0.0096` [`-0.0109`, `+0.0300`] (`36/64`), Qwen Δacc = `+3.65 pp`.
- **`Joint-Bayes-MMSE_vs_RS36_32_SoftFallback`**: Full LPIPS gain = `+0.0049` [`+0.0013`, `+0.0088`] (`39/64`), Full DINO gain = `+0.0065` [`-0.0119`, `+0.0248`] (`33/64`), Qwen Δacc = `+8.33 pp`.

### SNR Point `err_2.5`: `E_b/N_0 = 4.89 dB` (FIT err `2.52` tok, DEV err `2.57` tok/36, fitted `τ = 0.5`, `RS(36,32)` ok=`51.0%`, `RS(36,30)` ok=`74.5%`)

| Receiver (`432` bits) | Full LPIPS (GT) | `B_unt` LPIPS (GT) | Full DINO (GT) | `B_unt` DINO (GT) | PSNR (dB) | Qwen Acc (%) |
|---|---:|---:|---:|---:|---:|---:|
| `Hard-Channel` | `0.3726` | `0.4045` | `0.4941` | `0.4020` | `14.27` | `79.17` |
| `Soft-LLR-Erase-Mean` | `0.3733` | `0.4047` | `0.4941` | `0.3993` | `14.27` | `80.21` |
| `Joint-Bayes-MAP` | `0.3693` | `0.4014` | `0.4940` | `0.4088` | `14.36` | `77.08` |
| `Joint-Bayes-MMSE` | `0.3689` | `0.3998` | `0.4893` | `0.4195` | `14.40` | `80.21` |
| `Equal-Bit-CRC4` | `0.3888` | `0.4151` | `0.4551` | `0.4031` | `14.35` | `77.60` |
| `Equal-Bit-RS36_32` | `0.4125` | `0.4318` | `0.3939` | `0.3698` | `14.13` | `70.83` |
| `Equal-Bit-RS36_30` | `0.3947` | `0.4197` | `0.4422` | `0.3974` | `14.27` | `77.60` |
| `Equal-Bit-RS36_32_SoftFallback` | `0.3739` | `0.4050` | `0.4887` | `0.4230` | `14.37` | `75.52` |

- **`Joint-Bayes-MMSE_vs_Equal-Bit-CRC4`**: Full LPIPS gain = `+0.0200` [`+0.0160`, `+0.0241`] (`56/64`), Full DINO gain = `+0.0342` [`+0.0158`, `+0.0533`] (`41/64`), Qwen Δacc = `+2.60 pp`.
- **`Joint-Bayes-MMSE_vs_Equal-Bit-RS36_32`**: Full LPIPS gain = `+0.0437` [`+0.0367`, `+0.0510`] (`61/64`), Full DINO gain = `+0.0954` [`+0.0717`, `+0.1194`] (`56/64`), Qwen Δacc = `+9.38 pp`.
- **`Joint-Bayes-MMSE_vs_Equal-Bit-RS36_30`**: Full LPIPS gain = `+0.0258` [`+0.0198`, `+0.0323`] (`57/64`), Full DINO gain = `+0.0472` [`+0.0240`, `+0.0694`] (`44/64`), Qwen Δacc = `+2.60 pp`.
- **`Joint-Bayes-MMSE_vs_RS36_32_SoftFallback`**: Full LPIPS gain = `+0.0051` [`+0.0017`, `+0.0085`] (`39/64`), Full DINO gain = `+0.0006` [`-0.0147`, `+0.0160`] (`33/64`), Qwen Δacc = `+4.69 pp`.

### SNR Point `err_5.0`: `E_b/N_0 = 4.02 dB` (FIT err `5.00` tok, DEV err `4.84` tok/36, fitted `τ = 0.5`, `RS(36,32)` ok=`12.5%`, `RS(36,30)` ok=`24.0%`)

| Receiver (`432` bits) | Full LPIPS (GT) | `B_unt` LPIPS (GT) | Full DINO (GT) | `B_unt` DINO (GT) | PSNR (dB) | Qwen Acc (%) |
|---|---:|---:|---:|---:|---:|---:|
| `Hard-Channel` | `0.3788` | `0.4075` | `0.4828` | `0.4026` | `14.17` | `79.17` |
| `Soft-LLR-Erase-Mean` | `0.3788` | `0.4063` | `0.4840` | `0.4033` | `14.22` | `78.12` |
| `Joint-Bayes-MAP` | `0.3724` | `0.4012` | `0.4890` | `0.3995` | `14.30` | `81.25` |
| `Joint-Bayes-MMSE` | `0.3724` | `0.4028` | `0.4839` | `0.4047` | `14.37` | `80.21` |
| `Equal-Bit-CRC4` | `0.3934` | `0.4180` | `0.4430` | `0.3880` | `14.33` | `73.44` |
| `Equal-Bit-RS36_32` | `0.4424` | `0.4515` | `0.3245` | `0.3279` | `13.95` | `69.27` |
| `Equal-Bit-RS36_30` | `0.4339` | `0.4478` | `0.3453` | `0.3424` | `13.99` | `70.31` |
| `Equal-Bit-RS36_32_SoftFallback` | `0.3775` | `0.4080` | `0.4713` | `0.3938` | `14.36` | `77.08` |

- **`Joint-Bayes-MMSE_vs_Equal-Bit-CRC4`**: Full LPIPS gain = `+0.0210` [`+0.0171`, `+0.0251`] (`60/64`), Full DINO gain = `+0.0409` [`+0.0213`, `+0.0607`] (`47/64`), Qwen Δacc = `+6.77 pp`.
- **`Joint-Bayes-MMSE_vs_Equal-Bit-RS36_32`**: Full LPIPS gain = `+0.0700` [`+0.0630`, `+0.0769`] (`64/64`), Full DINO gain = `+0.1594` [`+0.1298`, `+0.1893`] (`58/64`), Qwen Δacc = `+10.94 pp`.
- **`Joint-Bayes-MMSE_vs_Equal-Bit-RS36_30`**: Full LPIPS gain = `+0.0615` [`+0.0542`, `+0.0687`] (`63/64`), Full DINO gain = `+0.1387` [`+0.1089`, `+0.1680`] (`55/64`), Qwen Δacc = `+9.90 pp`.
- **`Joint-Bayes-MMSE_vs_RS36_32_SoftFallback`**: Full LPIPS gain = `+0.0051` [`+0.0020`, `+0.0083`] (`42/64`), Full DINO gain = `+0.0127` [`-0.0041`, `+0.0294`] (`35/64`), Qwen Δacc = `+3.12 pp`.

## Mechanistic Synthesis & Scientific Caveats

1. **Discovery of a 4th Regime in `S2` — Iso-Quality Chaotic Autoregressive Trajectory Bifurcation**:
   - **Not `H2` (`VQ-VAE` entanglement)**: `Render-Only-Sub` causes essentially zero leakage into `B_untouched` (`LPIPS vs Clean-AR = 0.0000–0.0001`, `||Δf_k||²_unt = 0.00`), falsifying representation entanglement across `>= 64 px` gaps.
   - **Not `H3` (global residual self-correction)**: Although `B_hit` shows a small negative local inner product `⟨Δf_k, Δf_AR⟩ = -3.26 / -1.40 / -1.94` (negative on `57/64, 54/64, 42/64`, cosine `-0.012` to `-0.024`), global AR divergence `||Δf_AR||² ≈ 1,944–2,078` exceeds `||Δf_k||² ≈ 5.3–11.8` by `~175×–365×`, so `Free-AR-Sub` never reduces total error below `Render-Only-Sub`.
   - **Not `H1` (semantic/factual AR spillover)**: Even though `Free-AR-Sub` diverges sharply from `Clean-AR` inside `B_untouched` (`LPIPS vs Clean-AR = +0.1605 / +0.1598 / +0.1680`, `99.9–100.0%` AR share, `64/64` images; `DINO drop = +0.2688–+0.2856`; `k=4` diagnostic `+0.2675–+0.2830`), the immediate next-scale teacher-forced `B_untouched` KL is only **`0.0007–0.0013` nats/token** (vs `0.072–0.142` in `B_hit`), full-image LPIPS vs `Clean-GT` is unchanged (`Δ = +0.0005 / -0.0004 / +0.0011`, all 95% CIs cross `0`), and `Qwen2-VL-2B` grounding on `B_untouched` does not degrade (`Clean-AR 79.7%` vs `Free-AR 78.1% / 89.1% / 84.4%`). Thus a `~0.001`-nat logit nudge triggers a **chaotic fine-scale discrete trajectory jump onto an iso-quality texture realization** of the same distant object — explaining why `S3` `Erase-PriorMean` exhibits the exact same `~0.16` jump vs `Clean-AR` and `~0.369` LPIPS vs `Clean-GT` (`S3 FAIL`).
2. **Honest Decomposition of `S4–S5` (`POST_KILL_DIAGNOSTIC_ONLY`)**:
   - Uncoded `Joint-Bayes-MAP` cuts scale-6 token errors by `~38–40%` (`1.14 -> 0.71`, `2.57 -> 1.53`, `4.84 -> 2.98`) with zero extra bits, and `Joint-Bayes-MMSE` achieves the best full-image LPIPS (`0.3677 / 0.3689 / 0.3724`) and PSNR (`14.42 / 14.40 / 14.37 dB`) of all 8 tested 432-bit receivers, beating `Hard-Channel` (`+0.0021 / +0.0037 / +0.0064` LPIPS, all CIs `> 0`), `Soft-LLR-Erase-Mean` (`+0.0028 / +0.0044 / +0.0064`), and even the bonus `RS(36,32)+SoftFallback` hybrid (`+0.0049 / +0.0051 / +0.0051`, all CIs `> 0`).
   - **Critical Law-1 Caveat**: While `Soft-LLR-Erase-Mean` and `Joint-Bayes-MAP` pass the preregistered `S5` gate at `2/3` SNRs (and `Joint-Bayes-MMSE` crushes `RS(36,32)/RS(36,30)/CRC-4` by `+0.020–+0.070` LPIPS at `err_2.5/err_5.0`), raw uncoded **`Hard-Channel`** *already* beats hard-decision `RS(36,32)`, `RS(36,30)`, and `CRC-4` at all 3 SNRs! Thus the huge margin over `RS` reflects **short-block hard-decision RS rate-loss + cliff collapse (`51% / 12.5%` decode success at `4.89 / 4.02 dB`)** vs graceful uncoded degradation (not `H1` spillover suppression), while the true zero-bit `VAR`-prior soft-decoding gain above uncoded `Hard-Channel` is real and consistent but modest (`+0.0021` to `+0.0064` LPIPS; DINOv2 CIs cross `0`).


