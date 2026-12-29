# AUDIT AMENDMENT — `R50-V1` (`PASS_WITH_AMENDMENTS` — All `5,376` Rows Reproduced to `5.55×10⁻¹⁷`; Mandatory CRC-8, Terminology & Cohort Disclosures Applied)

- **Audit Report**: [`rounds/R50/reviews/R50_audit_V1_codex.md`](../../rounds/R50/reviews/R50_audit_V1_codex.md) (`agy-codex`, `gpt-6.3-astra`, `--read-only --ephemeral --effort xhigh`, `13m12s`, `0.0` GPU-min)
- **Binding Verdict**: **`PASS_WITH_AMENDMENTS`** (`max_abs_err = 5.5511×10⁻¹⁷` across all `5,376` per-image rows, `840` arm stats, `360` contrast fields, `648` bootstrap endpoints [`0` error], `1,536/1,536` Polar CRC flags independently replayed on CPU; `0/3,057` historical COCO overlap and `0/128` locked reserved COCO confirmation overlap verified!).
- **Preservation Attestation**: All audited files (`polar_scl_codec.py`, `run_r50_v1.py`, `r50_v1_dataset_128.csv`, `r50_v1_conditional_entropy.csv`, `r50_v1_per_image.csv`, `r50_v1_summary.json`) are preserved **100% unmodified**; all seven mandatory audit amendments are applied verbatim below and in `REPORT.md` & `R50_summary_zh.md`.

---

## Mandatory Audit Disclosures & Calibrations (`F1–F7` from `R50_audit_V1_codex.md`)

1. **Actual Polar CRC-8 vs CRC-16 Undetected Error Decomposition (`F1`, High Severity)**:
   - Independent 1,024-trial AWGN codec stress tests + full 1,536-flag CPU replay of the 128 actual images established:
     - **Regime A `CRC-8` (`288+8` bits, `L=8` paths)**: `7.0313%` (`72/1,024`) undetected error rate at `−2 dB` and `1.4648%` (`15/1,024`) at `0 dB`. On the actual `N = 128` images:
       - `A6_PolarSCL_Top256Rank`: `−2 dB` **`3/3` CRC passes were undetected errors (`0` true decodes!)**; `0 dB` `94` passes / `1` undetected error (`93` true); `+2 dB` `128/0`.
       - `A7_PolarSCL_Subset24`: `−2 dB` **`7/7` CRC passes were undetected errors (`0` true decodes!)**; `0 dB` `98` passes / `2` undetected errors (`96` true); `+2 dB` `128/0`.
       - Consequently, `A7`'s nominal `−2 dB` readability edge (`83/128` vs `Prior_Only 80/128`) came entirely from undetected erroneous packets and CANNOT be interpreted as successful digital recovery.
     - **Regime B `CRC-16` (`660+16` & `360+16` bits, `L=8` paths)**: **`0 / 1,024`** undetected errors across all tested low-SNR trials (95% one-sided upper bound `~0.29%`) and **`0` undetected errors** across all `768` actual image decodes (`B5`: `0/0` at `−2 dB`, `123/0` at `0 dB`, `128/0` at `+2 dB`; `B6`: `128/0` at all three SNRs!).
   - For uncoded arms (`A1–A5, B1–B4`), `crc_pass=1` in CSV is a placeholder (`N/A`); future schemas must separate `crc_pass`, `payload_exact`, `undetected_err`, and `fallback_used`.
2. **Stage 1 Cross-Entropy Terminology (`F2`)**:
   - Stage 1 reports **empirical teacher-forced model cross-entropy** (`10.4657 b/tok` at Scale 6 vs `11.8036 b/tok` checkpoint EMA marginal entropy -> **`12.79%` ideal model-based saving**, `376.77` ideal bits/image, `1/128 <= 288b`, `2/128 <= 324b`, `45.16%` FP32 top-256 coverage) — NOT an implemented finite-precision lossless arithmetic codec.
3. **FP16 Rank Tie Dependency & Explicit Lossiness of `A6` (`F3, F4`)**:
   - `run_r50_v1.py` cached Stage-1 logits in `FP16` before Stage-2 ranking (`561` tied ground-truth scores inside top-256; explicit token-ID tie ordering reproduced all `1,536/1,536` CRC flags). Future implementations must freeze canonical FP32 ranking + tie-breaking. `A6` is explicitly **lossy** (`54.84%` of Scale-6 tokens fall outside top-256 and alias to rank `0`).
4. **Custom Rate-Matched Polar-SCL Description (`F5`)**:
   - `polar_scl_codec.py` is a **custom GA-constructed, natural-order shortened / repetition-rate-matched CRC-aided min-sum Polar-SCL (`L=8`)** codec (NOT exact 3GPP TS 38.212 bit-reversal / sub-block-interleaved 5G NR). Exact 5G-NR compliance claims are withdrawn.
5. **Mixed Cohort Eligibility & Subgroup Stability (`§2, §5.4`)**:
   - `R45_DEV64` (`64` images) inherited `R25-P1`'s two-object separation filter (`0` single-category images, median target crop fraction `16.54%`), whereas `FRESH64` (`64` images) used single-object central crop visibility (`18` single-category images, median target crop fraction `21.25%`). Both cohorts are strictly disjoint from `3,057` historical IDs and `128` reserved confirmation images, and ALL three core Regime B wins hold in the same direction across BOTH subgroups (`B6−B4 @ −2 dB: +25 / +28`; `B5−B4 @ 0 dB: +24 / +32`; `B5−B4 @ +2 dB: +9 [p=0.064] / +13 [p=0.0044]`).
6. **Exploratory Designations, Holm Multiplicity & Tie Sensitivity (`F7, §5.2, §5.5`)**:
   - **`B6_E2E_UEP_PolarSCL_s1to4`** (`−2 dB` design SNR, `R=0.344`) and **`A3_Joint_MAP_Native − A1_Hard_Native`** at `0 dB` (`+10.16 pp [+3.91, +17.19], 17/4, p=0.00720`) are explicitly labeled **exploratory**.
   - All three headline Regime B coarse-prefix Polar-SCL wins (`B6−B4 @ −2 dB`, `B5−B4 @ 0 dB`, `B5−B4 @ +2 dB`) survive **Holm correction across all 36 submitted contrasts** AND survive changing Qwen's `Yes` decision rule from `>= 0.5` to strict `> 0.5` (84 `YN_pair` outcomes flip across the 5,376 rows; all 10 qualifying positive submitted contrasts remain significant). Conversely, `B4−B1 @ +2 dB` (`+14.06 pp, unadjusted p=0.0175`) has Holm-adjusted `p=0.4734`.
   - Any future adaptive mode switching between `B5` (`s1..5`) and `B6` (`s1..4`) must explicitly bill how the operating mode / SNR index is communicated.
7. **Scope of Audit**: CPU audit independently reproduced all statistics, frozen-weight cross-entropies, `PCA-2opt` geometry (`1.019756`), and all `1,536` Polar flags; full neural re-inference of `Qwen2-VL-2B`, `LPIPS`, and `DINOv2` was `NOT_RUN`.
