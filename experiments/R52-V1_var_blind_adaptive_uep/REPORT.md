# R52-V1 Experiment Report (Audit-Calibrated): Blind Four-Mode Coded Adaptive UEP `VAR-d16` Receiver & `AllDig_Joint1074` Outage Decomposition

- **Audit Status**: **`PASS_WITH_AMENDMENTS`** (`rounds/R52/reviews/R52_audit_V1_codex.md`, `agy-codex --read-only --ephemeral --effort xhigh`, `12m07s`, `0.0` GPU-min; **`max_abs_err = 0.0`** across all `924` audited numerical fields, `1,728` per-image rows, `1,280/1,280` coded-arm telemetry records, and `1,028` independently replayed physical `CRC-16 Polar-SCL` calls on frozen CPU weights with `0` observed undetected errors; **`0/128` locked `COCO` confirm overlap**). Full binding corrections (`F1–F8`) are recorded in `AUDIT_AMENDMENT.md`. Original audited files (`run_r52_v1.py`, `r52_v1_dataset_64.csv`, `r52_v1_per_image.csv`, `r52_v1_summary.json`) are preserved unmodified.
- **Protocol & Scope (Closing `R51-AUDIT-V1` `F1, F3, F4, F7, F8` & Incorporating `R52-AUDIT-V1` `F1–F8`)**:
  - **Four-Mode Blind Coded Routing (`3`-Bit / `18`-Use Header + `1,074` Payload Uses = `1,092` Exact Uses)**: Physical `6×`-repeated 3-bit header (`d_min = 6` across all 8 codewords) encodes four active coded modes (`0=M0_Polar1074_s1to4`, `1=M1_Polar1074_s1to5`, `2=M2_Hybrid_P918_SoftMAP13`, `3=M3_AllDig_Joint1074_s15s6`; modes `4–7` invoke empty-prefix fallback; third bit is constant `0` across active coded modes). `M4_Uncoded_SeqMMSE_PCA2opt` (`1,092` uses) is evaluated as a separately configured uncoded comparator without a header.
  - **100% Blind Coded Receiver (`ZERO` GT Shortcuts)**: `blind_decode_coded_frame(y_hdr_18, y_pay_1074, sigma)` accepts ONLY noisy channel floats and `sigma` (perfect TX-side SNR knowledge and known RX noise variance `sigma` remain explicit CSI assumptions; common paired standard-normal noise vectors are shared across arms/SNRs per photograph).
  - **Uniform `batch = 6` Evaluation & Residual Jitter Disclosure (`F3`)**: Verified `0.00e+00` difference (`0` YN/MCQ flips) between `Prior_Only_s1to5` and `Fixed_M1` at `+1.0/+2.0 dB` (`64/64` exact prefixes), eliminating `R51`'s differing-batch-size confound. Across the `256` reused adaptive duplicates occupying different slots in the `batch = 6` tensor, `64/256` `LPIPS` values show negligible residual float jitter `<= 1.192e−7` (`0` differences on `P_pos`, `P_neg`, `YN`, `MCQ`, or `DINO`).
  - **Five-Exclusion Cohort (`N = 64`, `R52_UNIFIED_FRESH64`)**: Down-scoped from planned `N = 128, batch = 3` to stay inside the hard `360.0` GPU-min cap (`F7`). Drawn from `1,030` eligible `COCO2017 val2017` photos with `0` overlap across all 5 exclusions (`3,057` hist, `128` locked reserved confirm, `80` R25, `128` R50, `128` R51) and deferred post-selection SHA-256 hashing (`6` photos overlap unlocked unexecuted `R20 FIT` and `6` overlap unlocked `R20 DEV`; `R50`'s prior candidate-stage hashing predated `R52` selection).
  - **Compute Accounting (`F7`)**: Attempt 0 (`N=128, batch=3`, cancelled at `704 s` as budget guard): `11.7333` GPU-min + Official (`N=64, batch=6`, GPU 0, peak `6.332 / 7.721 GiB`): `17.6018` GPU-min = **`29.3351` GPU-min** (combined R52 = `47.8418` vs initial `22.0` round target; rolling window `359.9268 / 360.0000` GPU-min).

---

## 1. 4-SNR Pooled Performance (`SNR ∈ {-2.0, 0.0, +1.0, +2.0} dB`, Unit = `N = 64` Photos; Nominal Pooled Intervals)

- **Anchors** *(CRC/exact fields `N/A`)*: `Clean_GT` (`YN = 95.31%`, `MCQ = 100.0%`, `LPIPS = 0.0000`) | `NoiseFree_s1to6` (`YN = 71.88%`, `MCQ = 96.88%`, `LPIPS = 0.3231`, `DINO = 0.5624`) | `Prior_Only_s1to5` (`YN = 60.94%`, `MCQ = 87.50%`, `LPIPS = 0.3956`, `DINO = 0.4443`).
- **Physical Decoder & Reuse Accounting (`F2`)**: `1,024` unique fixed coded transmissions + `4` `ri == 0` determinism verification replays = **`1,028` physical `CRC-16 Polar-SCL` calls** (`0` observed undetected errors; `618` CRC passes = `618` exact CRC-protected prefixes; `M2`'s `156` uncoded soft-MAP bits lie outside CRC coverage). `Adaptive_Blind_UEP` (`256` predetermined SNR-routed observations reusing `res_by_mode[adapt_m]`) achieved `63/64` (`98.4%`, inheriting the single `−2 dB` misroute on image `481390`, which failed CRC and invoked safe fallback) at `−2.0 dB` and `64/64` (`100.0%`) at `0.0 / +1.0 / +2.0 dB`.

| Arm (`1,092` Exact BPSK Uses) | 4-SNR Pooled `YN_pair` *(nominal CI / strict `>0.5`)* | 4-SNR `MCQ` | 4-SNR `LPIPS` *(nominal CI)* (↓) | `Adaptive − Arm` `ΔYN` *(nominal CI)* | `Adaptive − Arm` `ΔLPIPS` *(nominal CI)* |
|---|---:|---:|---:|---:|---:|
| **`Adaptive_Blind_UEP`** (`M0→M1→M1→M2`) | **`56.64% [46.5, 66.4]`** *(54.69%)* | **`85.16%`** | **`0.4261 [0.4075, 0.4454]`** | *baseline* | *baseline* |
| `Fixed_M0_Polar1074_s1to4` (`R=0.350`) | `51.56% [39.1, 64.1]` *(48.44%)* | `81.25%` | `0.4663 [0.4493, 0.4838]` | `+5.08 pp [-3.13, +13.28]` *(unconfirmed)* | **`-0.0402 [-0.0522, -0.0269]`** *(nominal)* |
| `Fixed_M1_Polar1074_s1to5` (`R=0.629`) | `43.75% [34.8, 52.3]` *(42.58%)* | `69.14%` | `0.5445 [0.5261, 0.5639]` | **`+12.89 pp [+8.59, +17.19]`** | **`-0.1184 [-0.1237, -0.1124]`** |
| `Fixed_M2_Hybrid_P918_SoftMAP13` | `32.03% [25.8, 37.9]` *(30.86%)* | `57.42%` | `0.6602 [0.6402, 0.6801]` | **`+24.61 pp [+17.97, +30.86]`** | **`-0.2342 [-0.2521, -0.2164]`** |
| `Fixed_M3_AllDig_Joint1074_s15s6` (`R=0.797`) | `12.89% [9.8, 16.0]` *(12.50%)* | `35.94%` | `0.8209 [0.8002, 0.8413]` | **`+43.75 pp [+35.55, +51.95]`** | **`-0.3948 [-0.4155, -0.3743]`** |
| `Fixed_M4_Uncoded_SeqMMSE_PCA2opt` | `21.88% [14.8, 29.3]` *(21.88%)* | `55.08%` | `0.5685 [0.5508, 0.5870]` | **`+34.77 pp [+26.17, +43.75]`** | **`-0.1424 [-0.1621, -0.1229]`** |

---

## 2. Per-SNR Breakdown (`N = 64`) & `M2` vs `M3` Outage Decomposition (`F4, F5, F8`)

| SNR | `Adaptive_Blind_UEP` (`YN / LP / CRC`) | `M0 s1–4` (`YN / LP`) | `M1 s1–5` (`YN / LP / CRC`) | `M2 Hybrid P918` (`YN / LP / CRC`) | `M3 AllDig Joint1074` (`YN / LP / CRC`) | `M4 Uncoded MMSE` (`YN / LP`) |
|---:|---:|---:|---:|---:|---:|---:|
| `-2.0 dB` | **`51.6% / 0.4721 / 98.4%`** | `51.6% / 0.4721` | `0.0% / 0.9295 / 0%` | `0.0% / 0.9295 / 0%` | `0.0% / 0.9295 / 0%` | `9.4% / 0.7159` |
| `0.0 dB` | **`53.1% / 0.4572 / 89.1%`** | `51.6% / 0.4644` | `53.1% / 0.4572 / 89.1%` | `3.1% / 0.8840 / 7.8%` | `0.0% / 0.9295 / 0%` | `18.8% / 0.6004` |
| `+1.0 dB` | **`60.9% / 0.3956 / 100%`** | `51.6% / 0.4644` | `60.9% / 0.3956 / 100%` | `64.1% / 0.4482 / 87.5%` | `1.6% / 0.9200 / 1.6%` | `23.4% / 0.5160` |
| `+2.0 dB` | **`60.9% / 0.3793 / 100%`** | `51.6% / 0.4644` | `60.9% / 0.3956 / 100%` | **`60.9% / 0.3793 / 100%`** | `50.0% / 0.5048 / 75.0%` | `35.9% / 0.4415` |

### Audit-Calibrated Scientific Disposition
1. **Supported Primary Semantic Finding (`F1, F8`)**: All four per-SNR comparisons of `Adaptive_Blind_UEP` over `Fixed_M4_Uncoded_SeqMMSE_PCA2opt` survive `Holm-24` correction (`+42.19 / +34.38 / +37.50 / +25.00 pp`, `p_Holm24 = 1.90e−6 / 8.92e−4 / 1.35e−4 / 2.03e−3`) and remain significant under strict `> 0.5` scoring (which flips `26` outcomes across `10` photos due to probability ties).
2. **Adaptive vs Strongest Fixed Arm `M0` (`F1`)**: Pooled `ΔLPIPS = −0.04024 [−0.05218, −0.02695]` is **supported (nominal)**, while pooled `ΔYN = +5.08 pp [−3.13, +13.28]` (strict `+6.25 pp [−2.34, +14.84]`, exact paired sign-flip `p = 0.263`) is **UNCONFIRMED** — we do not claim confirmed pooled semantic dominance over `M0`.
3. **Outage-Resilience Mechanism for `M2` vs `M3 (AllDig_Joint1074)` (`F5`)**: `M2` crushes `M3` at `+1.0 dB` (`+62.50 pp, p_Holm24 = 4.37×10⁻¹¹, ΔLPIPS = −0.4718`). At `+2.0 dB`, `ΔYN = +10.94 pp` (`10/3`, raw `p = 0.0923`, `p_Holm24 = 1.0`) is unconfirmed, and image-level decomposition shows that **all `+7` net `YN` gains and `ΔLPIPS = −0.5409` arise on the `16` images where `M3` failed CRC**, whereas on the **`48` jointly successful images**, `M2 − M3` yields **`0` net `YN` wins and `ΔLPIPS = +0.0131` (`M3` has better mean `LPIPS`)**. Thus the realized advantage reflects **outage resilience under these specific rate allocations**, not intrinsic fine-layer superiority over joint digital coding.
4. **Hybrid (`M2`) vs `M1` at `+2.0 dB` (`F4`)**: Replicates the direction of `R51`'s **nominal `LPIPS` benefit (`−0.01632 [−0.02152, −0.01115]`)**, with semantic superiority remaining **UNCONFIRMED** (`ΔYN = 0.00 pp [−10.94, +10.94]`, `6/6`, `p = 1.0`; descriptive `MCQ +4.69 pp [−3.13, +12.50]`, `DINO +0.0214 [−0.0033, +0.0479]`).
5. **Holdout Isolation**: All `128` locked reserved `COCO` confirmation photos remain **100% sealed (`0/128`)**.
