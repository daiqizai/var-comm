# R51-V1 Experiment Report (Audit-Calibrated): Unified-Cohort `VAR-d16` Fixed-Arm `UEP-Hybrid` (`CRC-16 Polar` + Soft `MAP/MMSE`) & Discrete `Joint-MAP` Replication

- **Audit Status**: **`PASS_WITH_AMENDMENTS`** (`rounds/R51/reviews/R51_audit_V1_codex.md`, `agy-codex --read-only --ephemeral --effort xhigh`, `9m57s`, `0.0` GPU-min; **`max_abs_err = 0.0`** across all `1,467` audited numerical summary fields & `4,224` per-image records; full CPU frozen-weight token extraction & Polar-SCL channel replay verified all `2,304/2,304` coded-arm telemetry records with `0` mismatches & `0` observed undetected errors; full neural re-evaluation of Qwen2-VL/LPIPS/DINOv2 `NOT_RUN`). All `F1–F8` binding corrections are recorded in `AUDIT_AMENDMENT.md`. Original audited files (`run_r51_v1.py`, `polar_scl_codec_v2.py`, `r51_v1_dataset_128.csv`, `r51_v1_per_image.csv`, `r51_v1_summary.json`) are preserved unmodified.
- **Unified Single-Rule Clean Cohort (`N = 128`)**:
  - Drawn from `1,158` eligible `COCO2017 val2017` photos (`0.06 <= frac_crop <= 0.65`, `frac_box >= 0.75`, deterministic `SHA-256` order `"R51-V1-ORDER:{id}"`, deferred post-selection hashing).
  - **Strict Disjointness**: **`0 / 3,057`** historical COCO overlap, **`0 / 128`** locked reserved COCO confirmation overlap (`0/128` sealed), **`0 / 80`** R25 FIT+DEV overlap, **`0 / 128`** R50-V1 overlap. *(Disclosure: `17` images overlap unlocked `R20 FIT` and `7` overlap unlocked `R20 DEV` from deferred unexecuted `R20-C2`; all `128` appeared in `R50`'s pre-selection candidate hash scan — fresh relative to all evaluated cohorts.)*
- **Compute & VRAM**: `762.18 s` (**`12.7031` A800 GPU-min** on GPU 3; peak `6.531 GiB` allocated / `7.652 GiB` reserved).

---

## 1. Main Fixed-Arm Aggregate Results (`N = 128`, Paired BPSK/AWGN)

- **Anchors**: `Clean_GT` (`YN_pair = 89.84%`, `MCQ = 97.66%`, `LPIPS = 0.0000`, `DINO = 1.0000`) | `NoiseFree_s1to6` (`YN_pair = 73.44%`, `MCQ = 93.75%`, `LPIPS = 0.3236`, `DINO = 0.5420`) | `Prior_Only_s1to5` (`YN_pair = 57.03%`, `MCQ = 89.84%`, `LPIPS = 0.3928`, `DINO = 0.4403`).
- **Physical Codec & Header Accounting (F1/F2)**: Across all `2,304` coded-arm records (`1,451` passing + `853` fallback), **`1,682` physical `CRC-16 Polar-SCL(L=8)` decoder calls** produced `1,305` CRC passes and **`0` empirically observed undetected errors**. All `1,920/1,920` physical 12-bit repeated headers decoded correctly; however, because `B3` and `B5` shared `mode_id = 2` and the routine checked transmitted-mode equality, all Regime-B results are strictly scoped to **individually configured fixed-arm simulations** (no self-identifying adaptive receiver claimed).
- **Batch-Size Sensitivity Note (F4)**: Identical pixel outputs (`Prior_Only_s1to5` `batch=3` vs `B1@+1/+2 dB` `batch=10`) show minor probability jitter across `42` pos / `51` neg scores, shifting `1` boundary tie on `YN_pair` (`488710`, `57.03% → 57.81%`) and `1` MCQ (`255536`). Active within-SNR contrasts share `batch=10`.

### Regime A (`432` Exact BPSK Uses, Error-Free `s1–5`)

| SNR | Arm | `CRC / Exact` (`Undet`) | `YN_pair` `[95% CI]` *(strict `>0.5`)* | `MCQ` | `LPIPS` (↓) | `DINO` (↑) |
|---:|---|---:|---:|---:|---:|---:|
| `0.0 dB` | `A1_Hard_Native` | `N/A` | `55.47% [46.9, 64.1]` *(53.91%)* | `86.72%` | `0.3982` | `0.4288` |
| `0.0 dB` | **`A3a_Joint_MAP_Native`** | `N/A` | **`65.62% [57.0, 73.4]`** *(64.06%)* | `85.16%` | `0.3561` | `0.4935` |
| `0.0 dB` | `A3b_Joint_MAP_PCA2opt` | `N/A` | `62.50% [53.9, 71.1]` *(59.38%)* | `91.41%` | `0.3576` | `0.4757` |
| `0.0 dB` | `A5_Joint_MMSE_PCA2opt` | `N/A` | `63.28% [54.7, 71.9]` *(61.72%)* | `89.84%` | **`0.3531`** | `0.4776` |
| `0.0 dB` | **`A7_Polar16_Sub20`** (`R=0.593`) | `99.2% / 99.2% (0)` | **`66.41% [57.8, 74.2]`** *(65.62%)* | `90.62%` | `0.3534` | **`0.4980`** |
| `+1.0 dB` | `A1_Hard_Native` | `N/A` | `65.62% [57.0, 73.4]` *(62.50%)* | `88.28%` | `0.3798` | `0.4703` |
| `+1.0 dB` | `A3a_Joint_MAP_Native` | `N/A` | `66.41% [57.8, 74.2]` *(64.06%)* | `90.62%` | `0.3489` | `0.5076` |
| `+1.0 dB` | **`A3b_Joint_MAP_PCA2opt`** | `N/A` | **`69.53% [60.9, 77.3]`** *(68.75%)* | **`92.19%`** | `0.3489` | `0.5045` |
| `+1.0 dB` | `A5_Joint_MMSE_PCA2opt` | `N/A` | `61.72% [53.1, 70.3]` *(60.94%)* | `89.06%` | **`0.3443`** | `0.5032` |
| `+1.0 dB` | `A7_Polar16_Sub20` | `100.0% / 100.0% (0)` | `65.62% [57.0, 73.4]` *(64.84%)* | `90.62%` | `0.3532` | `0.4998` |
| `+2.0 dB` | `A1_Hard_Native` | `N/A` | `70.31% [62.5, 78.1]` *(65.62%)* | `88.28%` | `0.3627` | `0.4863` |
| `+2.0 dB` | `A3a_Joint_MAP_Native` | `N/A` | `68.75% [60.9, 76.6]` *(67.97%)* | `91.41%` | `0.3418` | `0.5166` |
| `+2.0 dB` | `A3b_Joint_MAP_PCA2opt` | `N/A` | `69.53% [60.9, 77.3]` *(67.19%)* | `90.62%` | `0.3393` | **`0.5307`** |
| `+2.0 dB` | `A5_Joint_MMSE_PCA2opt` | `N/A` | `64.84% [56.2, 73.4]` *(63.28%)* | `87.50%` | **`0.3376`** | `0.5110` |
| `+2.0 dB` | `A7_Polar16_Sub20` | `100.0% / 100.0% (0)` | `65.62% [57.0, 73.4]` *(64.84%)* | `90.62%` | `0.3532` | `0.4998` |

### Regime B (`1,092` Exact BPSK Uses = `12`-Bit Billed Header + `1,080` Payload; Fixed-Arm Simulations)

*(Note: `Exact` covers the coded coarse prefix for `B3/B4/B5` and both coded blocks for `B2`. Joint-digital `P1080` (`15` `s6` tokens) from the initial design was substituted by split `B2` (`P840+P240`, `14` `s6` tokens) and remains `NOT_RUN`; `B5` (`P924+SoftMAP13`) is classified as exploratory.)*

| SNR | Arm | `CRC / Exact` (`Undet`) | `YN_pair` `[95% CI]` *(strict `>0.5`)* | `MCQ` | `LPIPS` (↓) | `DINO` (↑) |
|---:|---|---:|---:|---:|---:|---:|
| `0.0 dB` | **`B1_UEP_Polar1080_s1to5`** (`R=0.626`) | **`93.8% / 93.8% (0)`** | **`54.69% [46.1, 63.3]`** *(53.91%)* | **`86.72%`** | **`0.4251`** | **`0.4099`** |
| `0.0 dB` | `B2_AllDig_Split (P840+P240)` | `0.0% / 0.0% (0)` | `0.00% [0.0, 0.0]` *(0.00%)* | `28.91%` | `0.9481` | `0.0069` |
| `0.0 dB` | `B3_Hybrid (P840+SoftMAP20)` | `0.0% / 0.0% (0)` | `0.00% [0.0, 0.0]` *(0.00%)* | `28.91%` | `0.9481` | `0.0069` |
| `0.0 dB` | `B4_Hybrid (P840+SoftMMSE20)` | `0.0% / 0.0% (0)` | `0.00% [0.0, 0.0]` *(0.00%)* | `28.91%` | `0.9481` | `0.0069` |
| `0.0 dB` | `B5_Hybrid (P924+SoftMAP13)` *(expl.)* | `9.4% / 9.4% (0)` | `7.03% [3.1, 11.7]` *(7.03%)* | `33.59%` | `0.8943` | `0.0511` |
| `+1.0 dB` | **`B1_UEP_Polar1080_s1to5`** | **`100.0% / 100.0% (0)`** | **`57.81% [49.2, 66.4]`** *(57.03%)* | **`89.06%`** | **`0.3928`** | **`0.4403`** |
| `+1.0 dB` | `B2_AllDig_Split (P840+P240)` | `16.4% / 16.4% (0)` | `8.59% [3.9, 13.3]` *(8.59%)* | `39.84%` | `0.8458` | `0.0798` |
| `+1.0 dB` | `B3_Hybrid (P840+SoftMAP20)` | `18.0% / 18.0% (0)` | `7.81% [3.1, 12.5]` *(7.81%)* | `39.84%` | `0.8447` | `0.0795` |
| `+1.0 dB` | `B4_Hybrid (P840+SoftMMSE20)` | `18.0% / 18.0% (0)` | `7.81% [3.1, 12.5]` *(7.03%)* | `38.28%` | `0.8446` | `0.0789` |
| `+1.0 dB` | `B5_Hybrid (P924+SoftMAP13)` *(expl.)* | `92.2% / 92.2% (0)` | `54.69% [46.1, 63.3]` *(50.78%)* | `84.38%` | `0.4227` | `0.4143` |
| `+2.0 dB` | `B1_UEP_Polar1080_s1to5` | `100.0% / 100.0% (0)` | `57.81% [49.2, 66.4]` *(57.03%)* | `89.06%` | `0.3928` | `0.4403` |
| `+2.0 dB` | `B2_AllDig_Split (P840+P240)` | `94.5% / 94.5% (0)` | `61.72% [53.1, 70.3]` *(58.59%)* | `90.62%` | `0.3880` | `0.4622` |
| `+2.0 dB` | `B3_Hybrid (P840+SoftMAP20)` | `96.1% / 96.1% (0)` | `60.16% [51.6, 68.8]` *(59.38%)* | `86.72%` | `0.3867` | `0.4620` |
| `+2.0 dB` | `B4_Hybrid (P840+SoftMMSE20)` | `96.1% / 96.1% (0)` | `57.81% [49.2, 66.4]` *(57.81%)* | `83.59%` | `0.3863` | `0.4588` |
| `+2.0 dB` | **`B5_Hybrid (P924+SoftMAP13)`** *(expl.)* | **`100.0% / 100.0% (0)`** | **`63.28% [54.7, 71.9]`** *(59.38%)* | **`90.62%`** | **`0.3727`** | **`0.4673`** |

---

## 2. Audit-Calibrated Scientific Conclusions (`F5–F8`)

1. **Coarse-Prefix Protection at Low SNR (Robust, `7/36` Holm-36 Significant)**:
   - At `0.0 dB` and `+1.0 dB`, `B1 (P1080)` overwhelmingly outperforms weaker coarse-protection arms (`B2/B3/B4 P840`: `+49.22` to `+54.69 pp`, `p_Holm36 <= 5.76×10⁻¹⁵`; `B5 P924` @ `0 dB`: `+47.66 pp`, `p_Holm36 = 9.34×10⁻¹⁴`), surviving strict `>0.5` scoring unchanged.
2. **Exploratory `B5 (P924+SoftMAP13)` at `+2.0 dB` — Nominal Perceptual Win, Unconfirmed Semantic Win**:
   - Relative to `B1`, `B5` improves nominal paired **`LPIPS` by `−0.02015 [−0.02360, −0.01671]`** (pointwise interval) while `YN_pair` (`+5.47 pp [−2.34, +13.28]`, `17/10`, `p = 0.248`, `Holm p = 1.0`) falls to **`+2.34 pp` (`p = 0.690`) under strict `>0.5` scoring** (`< 4.0 pp` design bar).
   - Relative to `B2/B3/B4`, image-level decomposition (`F6`) shows `B5` has **worse** mean `LPIPS` on the `123` `P840`-passing frames (`+0.00803 / +0.00935 / +0.00977`) and wins overall `LPIPS` point-estimate solely by avoiding the `5` `P840` coarse outages (pointwise CIs crossing zero), while `B5`'s small descriptive `YN_pair` lead (`+2 / +4 / +7` net images, `p = 0.845 / 0.541 / 0.248`) came mostly (`+1/+3/+6`) from `P840`-passing frames rather than the `5` outages (`+1/+1/+1`).
3. **Matched Fine-Layer Comparisons & Regime A Replication (Scoped Honestly)**:
   - `B3` vs `B4` cleanly isolates fine-layer `MAP` vs `MMSE` given realized `100%` headers (`+2.34 pp [−4.69, +9.38]`, `p = 0.664`, `ΔLPIPS = +0.00040`). `B3` vs `B2` (`−1.56 pp [−8.59, +6.25]`, reversing to `+0.78 pp` under strict `>0.5`) has a wide CI and differs in token count/protection/fallback — neither hybrid superiority nor semantic equivalence is established.
   - In Regime A (`0.0 dB`), `A3a_Joint_MAP_Native` vs `A1_Hard_Native` replicates `R50`'s point estimate (`+10.16 pp [+1.56, +18.75]`, `23/10`, unadjusted `p = 0.0351`, strict `p = 0.02945`, `Holm-36 p = 1.0`; nominal `ΔLPIPS = −0.04207 [−0.04765, −0.03669]`), while `A3b` vs `A5` shows an unresolved exploratory perceptual-vs-semantic trade-off (`+7.81 pp, p = 0.0755` @ `+1 dB`, `0` Regime-A contrasts pass Holm-36). A deployable self-identifying adaptive receiver (`B6 → B1 → B5`) remains `NOT_RUN`.
