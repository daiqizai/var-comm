# R50-V1 Report: Frozen `VAR-d16` Model Cross-Entropy, Matched-Channel-Use Polar-SCL vs Zero-Bit `PCA-2opt` Bayesian Soft-RX, and Separated Clean-vs-Noisy Prefix Semantic Readability (Audit-Calibrated Edition)

- **Audit Status**: Independently audited by `R50-AUDIT-V1` (`gpt-6.3-astra --read-only --effort xhigh`, [R50_audit_V1_codex.md](../../rounds/R50/reviews/R50_audit_V1_codex.md)) -> verdict **`PASS_WITH_AMENDMENTS`** (`max_abs_err = 5.55×10⁻¹⁷` across all `5,376` CSV rows, `648/648` bootstrap endpoints `0` error, `1,536/1,536` Polar CRC flags replayed on CPU; all mandatory amendments from [AUDIT_AMENDMENT.md](AUDIT_AMENDMENT.md) incorporated below).
- **Dataset & Holdout Isolation**: **`N = 128` strictly non-holdout `COCO2017 val2017` original photos** (`64` `R45_DEV64` two-object cohort + `64` `FRESH64` central-object cohort; verified **`0 / 3,057` historical overlap** and **`0 / 128` locked reserved COCO confirmation overlap**; `128/128` file SHA-256 verified).
- **Compute**: `40.3725` A800 GPU-min (`2,422.35 s` on GPU 0, peak `6.69 GiB` allocated / `8.45 GiB` reserved).
- **Codec Specification**: Custom GA-constructed, natural-order shortened (`512 -> 432`) and repetition-rate-matched (`1024 -> 1092`) CRC-aided min-sum Polar-SCL (`L = 8`) soft decoder (`polar_scl_codec.py`), paired with exact R46-V0 zero-bit static bijection `PCA-2opt` (`d1^2 = 1.019756` vs native `1.248709`).

---

## 1. Stage 1 — Frozen `VAR-d16` Teacher-Forced Model Cross-Entropy (`N = 128` COCO Photos)

| Scale (1-based) | Grid (`tok`) | Fixed Bits | Checkpoint EMA Marginal $H_s$ | Teacher-Forced AR Cross-Entropy (b/tok) | Ideal Saving vs 12b | Mean Ideal Bits / Image |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `1×1` (1) | 12 | `7.986` | `8.634` | `28.05%` | `8.6` |
| 2 | `2×2` (4) | 48 | `9.739` | `10.019` | `16.51%` | `40.1` |
| 3 | `3×3` (9) | 108 | `10.953` | `10.692` | `10.90%` | `96.2` |
| 4 | `4×4` (16) | 192 | `11.645` | `10.681` | `10.99%` | `170.9` |
| 5 | `5×5` (25) | 300 | `11.589` | `10.624` | `11.46%` | `265.6` |
| **6** | **`6×6` (36)** | **432** | **`11.804`** | **`10.466`** | **`12.79%`** | **`376.8`** |
| 7 | `8×8` (64) | 768 | `11.936` | `10.364` | `13.63%` | `663.3` |

**Takeaway (answering `R45-AUDIT §18.5`)**: On real `COCO2017` images under unconditional frozen `VAR-d16`, teacher-forced conditional cross-entropy at Scale 6 remains **`10.466 b/tok`** (`376.77` ideal bits out of `432`, only `12.79%` ideal saving; only **`1 / 128`** images have ideal length `<= 288` bits [`R=2/3`] and **`2 / 128`** `<= 324` bits [`R=3/4`]; FP32 top-256 conditional rank recall is only **`45.16%`**). Thus, lossless conditional entropy coding + strong rate-2/3 short-block FEC inside `432` binary channel uses is infeasible without explicit lossy payload reduction.

---

## 2. Stage 2 — Strictly Separated Two-Regime Paired BPSK/AWGN Results (`N = 128`)

Anchors (`0` channel noise): **`Clean_GT`**: `YN_pair = 93.75%` (`120/128`), `MCQ = 99.22%`, `LPIPS = 0.0000`; **`NoiseFree_s1to6`**: `YN_pair = 73.44%` (`94/128`), `MCQ = 92.97%`, `LPIPS = 0.3421`; **`Prior_Only_s1to5`** (`0` s6 bits): `YN_pair = 62.50%` (`80/128`), `MCQ = 85.94%`, `LPIPS = 0.4126`.

### 2.1 Regime B — Fully Billed End-to-End Noisy Prefix `s1..6` (`1,092` Exact BPSK Channel Uses)

| Arm (`1,092` exact BPSK uses) | `−2.0 dB` `YN_pair` / `LPIPS` (`CRC-16 ok/err`) | `0.0 dB` `YN_pair` / `LPIPS` (`CRC-16 ok/err`) | `+2.0 dB` `YN_pair` / `LPIPS` (`CRC-16 ok/err`) |
|---|---|---|---|
| `B1_E2E_Hard_Native` | `7.81%` / `0.6773` *(uncoded)* | `18.75%` / `0.6354` *(uncoded)* | `31.25%` / `0.5472` *(uncoded)* |
| `B2_E2E_Hard_PCA2opt` (`0` extra b) | `7.03%` / `0.6655` *(uncoded)* | `14.06%` / `0.6153` *(uncoded)* | `31.25%` / `0.5242` *(uncoded)* |
| `B3_E2E_Seq_MMSE_Native` | `1.56%` / `0.7501` *(uncoded)* | `10.94%` / `0.6478` *(uncoded)* | `36.72%` / `0.4928` *(uncoded)* |
| `B4_E2E_Seq_MMSE_PCA2opt` (`0` extra b) | `3.91%` / `0.7118` *(uncoded)* | `16.41%` / `0.6052` *(uncoded)* | `45.31%` / `0.4563` *(uncoded)* |
| **`B5_E2E_UEP_PolarSCL_s1to5`** (`R=0.619`) | `0.00%` / `0.9387` (`0/0` — **digital cliff!**) | **`60.16%` / `0.4345`** (`123/0`) | **`62.50%` / `0.4126`** (`128/0`) |
| **`B6_E2E_UEP_PolarSCL_s1to4`** *(exploratory, `R=0.344`)* | **`45.31%` / `0.4933`** (`128/0`) | `45.31%` / `0.4933` (`128/0`) | `45.31%` / `0.4933` (`128/0`) |

**Key Paired Contrasts in Regime B (All 3 Coarse-Prefix Polar Wins Survive Holm Correction Across 36 Contrasts & Strict `>0.5` Thresholding!)**:
- **`−2.0 dB` `B6 − B4`**: **`+41.41 pp [+32.81, +50.00]`**, `W2C/C2W = 54 / 1`, **`p = 3.11 × 10⁻¹⁵`**, `ΔLPIPS = −0.2185` (subgroups `R45_DEV64: +25`, `FRESH64: +28`).
- **`0.0 dB` `B5 − B4`**: **`+43.75 pp [+33.59, +53.13]`**, `W2C/C2W = 61 / 5`, **`p = 2.63 × 10⁻¹³`**, `ΔLPIPS = −0.1707` (subgroups `+24`, `+32`).
- **`+2.0 dB` `B5 − B4`**: **`+17.19 pp [+8.59, +25.78]`**, `W2C/C2W = 30 / 8`, **`p = 4.72 × 10⁻⁴`**, `ΔLPIPS = −0.0437` (subgroups `+9`, `+13`).
- **`+2.0 dB` `B4 − B1`** (soft JSCC vs uncoded Hard): `+14.06 pp [+3.13, +24.22]`, `35 / 17`, unadjusted `p = 0.0175` (Holm-adjusted `p = 0.4734`), `ΔLPIPS = −0.0909`.

### 2.2 Regime A — Conditional Scale-6 with Error-Free Prefix `s1..5` (`432` Exact BPSK Channel Uses)

| Arm (`432` exact BPSK uses; free `s1..5`) | `−2.0 dB` `YN_pair` / `LPIPS` (`CRC-8 ok/err`) | `0.0 dB` `YN_pair` / `LPIPS` (`CRC-8 ok/err`) | `+2.0 dB` `YN_pair` / `LPIPS` (`CRC-8 ok/err`) |
|---|---|---|---|
| `A1_Hard_Native` | `56.25%` / `0.4367` | `59.38%` / `0.4133` | `64.84%` / `0.3823` |
| `A2_Hard_PCA2opt` (`0` extra b) | `60.94%` / `0.4244` | `63.28%` / `0.4012` | `68.75%` / `0.3738` |
| **`A3_Joint_MAP_Native`** *(exploratory)* | `63.28%` / **`0.3928`** | **`69.53%`** / `0.3816` | `68.75%` / `0.3641` |
| `A4_Joint_MMSE_Native` | `62.50%` / `0.4015` | `63.28%` / `0.3813` | **`70.31%`** / `0.3645` |
| **`A5_Joint_MMSE_PCA2opt`** (`0` extra b) | `60.16%` / `0.3941` | `62.50%` / **`0.3758`** | `69.53%` / **`0.3589`** |
| `A6_PolarSCL_Top256Rank` (`R=0.685`, lossy) | `61.72%` / `0.4129` (`3 / 3 err!`) | `65.62%` / `0.3959` (`94 / 1 err`) | `66.41%` / `0.3901` (`128 / 0`) |
| `A7_PolarSCL_Subset24` (`R=0.685`) | `64.84%` / `0.4126` (`7 / 7 err!`) | `64.06%` / `0.3794` (`98 / 2 err`) | `67.19%` / `0.3680` (`128 / 0`) |

**Calibrated Regime A Conclusion**:
- **Perceptual `LPIPS` improvement confirmed**: `A5_Joint_MMSE_PCA2opt` reliably reduces `LPIPS` vs `A1_Hard_Native` (`−0.0425 / −0.0375 / −0.0235`) and adds a small but consistent zero-bit geometry gain on top of `A4_Joint_MMSE_Native` (`−0.0073 / −0.0055 / −0.0057`, 95% CIs excluding 0 at all 3 SNRs).
- **Strict semantic readability (`YN_pair`) NOT confirmed for MMSE or Polar**: No submitted Regime A contrast clears the preregistered `>= +5 pp & p < 0.05` semantic gate (`A5 − A1`: `p = 0.34–0.47`; `A5 − Prior`: `p = 0.078–1.0`); only exploratory **`A3_Joint_MAP_Native − A1_Hard_Native` at `0 dB`** clears unadjusted significance (`+10.16 pp [+3.91, +17.19], 17/4, p = 0.00720`).
- **CRC-8 False-Pass Lesson**: With `L = 8` list decoding, `CRC-8` suffered `13` undetected errors (`3/3` and `7/7` at `−2 dB`), whereas `CRC-16` in Regime B had **`0`** undetected errors across all `768` image decodes!

---

## 3. Unified Scientific Verdict for Instance C Directive Section 三.6

Separating **conditional Scale-6 (free prefix)** from **fully billed end-to-end transmission** completely reverses naive soft-JSCC conclusions on frozen `VAR-d16`:
1. With a **free error-free prefix**, `PCA-2opt + Joint-MMSE` improves `LPIPS` perceptually (`0` extra bits) but yields no statistically significant semantic readability (`YN_pair`) gain over `Prior_Only` or `Hard_Native`.
2. Under **honest end-to-end billing (`1,092` uses)**, **coarse-prefix protection via CRC-16 short-block Polar-SCL (`s1..4` at `−2 dB`, `s1..5` at `0/+2 dB`) + frozen AR fine-scale continuation** decisively beats uncoded sequential soft `MMSE + PCA-2opt` by **`+17.2` to `+43.8` pp (`p = 4.7×10⁻⁴` to `3.1×10⁻¹⁵`)** and cuts `LPIPS` by **`−0.044` to `−0.219`**, because uncoded soft-MMSE averaging on noisy coarse scales destroys global object layout while strong UEP coding preserves the autoregressive anchor cleanly.
