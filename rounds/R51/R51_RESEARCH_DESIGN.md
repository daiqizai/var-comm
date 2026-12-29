# Round 51 Research Design (`Instance C New Mission R9`)

- **Round / Instance**: Round 51 (`Instance C New Mission R9`) | Task `semcom-research-lead` | Branch `explore/semcom-lead-20261227`
- **GPU Budget Cap**: `<= 32.0` A800 GPU-min (`~10` GPU-min for `R51-C1` + `~20` GPU-min for `R51-V1`) out of `88.9427` GPU-min remaining in the rolling `360.0` GPU-min (`6.00` GPU-h) window, preserving `~56+` GPU-min headroom for Round 52 and the 13th Advisor Report (`R49–R52`).
- **Holdout Isolation Contract**: **ZERO access** to `ALOI-CONFIRM` (`0/1` sealed), **ZERO access** to `COCO2017` `128` locked reserved confirmation photos (`0/128` sealed), and **ZERO access** to all `18/18` historical locked holdouts.

---

## 1. Incremental Late-2026 Literature Check (Executed 2026-12-30)

Using `literature-search-arxiv` (respecting arXiv Terms of Use, 1 request per `>= 3` s), we queried late-2026 preprints across both tracks (`rounds/R51/literature/searches/arxiv_var_comm_2026.json` & `arxiv_multiview_fusion_erasure_2026.json`) and inspected full HTML text of the closest match:

1. **Wang, Lan, Xiang & Huang (2026-11-08, preprint, full HTML verified)**: *Source-Anchored Visual Autoregression for Extreme Image Compression (SAVAR)*, https://arxiv.org/abs/2611.11200v1.
   - **Overlap**: Uses frozen VAR VQ-VAE coarse early-scale tokens for extreme low-bitrate image coding (`< 0.01 bpp`) and explicitly observes that early-scale VAR tokens alone leave object identity underdetermined.
   - **Substantive Difference**: SAVAR is strictly **noiseless source compression** with an error-free text-caption side channel and trained VAR-d36 conditioning; it never studies physical noisy channels (`BPSK/AWGN`), short-blocklength `CRC-16 Polar-SCL` vs uncoded soft `MAP/MMSE`, unequal error protection across scales, or discrete-vs-continuous posterior decoding on a frozen `VAR-d16`.
2. **CoTAG (2026-12-12, preprint, abstract only)**: *Post-Training Visual Autoregressive Models in Native Code Space*, https://arxiv.org/abs/2612.20154v1, and **EAAR (2026-12-06, preprint, abstract only)**: *Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding*, https://arxiv.org/abs/2612.09566v1 — both operate purely in noiseless generation/RL/speculative decoding without physical channel coding or noisy-token posteriors.
3. **PNFSurf (2026-12-15, preprint, abstract only)**, https://arxiv.org/abs/2612.24706v1, and **ReGeoVLN (2026-12-01, preprint, abstract only)**, https://arxiv.org/abs/2612.01147v1 — use visibility/reliability weighting for multi-view 3D reconstruction / VLN under occlusion, but never connect reliability-weighted multi-view fusion to 3-packet higher-order erasure decision rules or out-of-object calibration/policy transfer.

---

## 2. Main Track (~80%): `R51-C1` — Three-Way Object-Disjoint Calibration, Subspace-Preserving Quality-Gated Fusion, & Cross-Domain (`COIL-100 → ALOI-CALIB`) Transfer

### Decisive Go/No-Go Question
In `R50-C1` (and `R50-AUDIT-C1`), `VGGT-L_LearnedAttn` boosted unseen-object `Acc3` (`+6.98 pp`) and `u3` (`7.05×`, shifting unseen eval roots UP to `[0.215, 0.283]`), yet lost `−0.01898 nat` at `calMid` because 2-way calibration reused the 50 head-training objects (`β=100` saturation, `cal [0.085, 0.200]`); meanwhile `DINOv2-B_LearnedAttn` suffered catastrophic out-of-object NLL collapse (`u1 = −9.89 nat`).
**Can (a) strict 3-way object-disjoint calibration (`50 Train / 25 Unseen Cal / 25 Eval × 4`) rescue `VGGT-L_LearnedAttn`'s policy transfer into genuine positive `Full − Static` gain, (b) subspace-preserving convex scalar `QualityGate` fusion cure `DINOv2-B`'s out-of-object collapse, and (c) zero-shot cross-domain training (`COIL-100 → ALOI-CALIB`) transfer multi-view quality fusion without `ALOI` head training?**

### Competing Explanations
- **H1 (Calibration-Leakage Mechanism)**: `R50-C1`'s `−0.01898 nat` loss on `VGGT-L_LearnedAttn` was caused strictly by reusing training objects to fit `(β_k, policy)`. Separating `25` unseen calibration objects eliminates `β=100` saturation, aligns `cal` roots with `[0.215, 0.283]`, and flips `calMid Full − Static` from negative to strictly positive (`95% CI > 0`).
- **H0 (Intrinsic Feature Overfit / Subspace Rotation)**: Even with 3-way calibration, unconstrained residual attention rotates unseen embeddings unstably (`DINOv2-B` collapse; `VGGT-L` weak cross-domain transfer), whereas pure convex `QualityGate` preserves 1-view identity (`|S|=1` exact) and either modestly improves multi-view utility or collapses to uniform `feature_avg` (`w_i ≈ 1/|S|`).

### Protocol, Baselines, Visible Information & Exact Metrics
- **Data**: `ALOI-CALIB` (`100` objects, 4 rotating object-disjoint folds of `50 Train / 25 Cal / 25 Eval`, exact `L2 = (1.40, 32, 0.15)`, seeds `2401, 2402`, **ZERO `ALOI-CONFIRM`**) + `COIL-100` (`100` objects, exact same `128×128` + `L2` + `15°` subgrid / `60°` triplets) for zero-shot cross-domain head training.
- **Backbones & Receivers (`16` total)**: `DINOv2-B` (86M FP32) & `VGGT-DINOv2-L` (304M BF16) × `{Frozen_FA, Frozen_CP, Frozen_SR, QualityGate_3Way, QualityGate_COILtoALOI, LearnedAttn_2Way, LearnedAttn_3Way, LearnedAttn_COILtoALOI}`.
- **Exact Core**: Uses `exact_policy_core_v2.py` (exact `Fraction` path, `P0-01` & `P1-01` fixed), canonical CPU `brentq` solver, and reports BOTH `Full − Static(cal)` AND `Full − BestFixedEval` (exposing any wrong-static-baseline artifact), plus `Full − Six`, `D − Static`, `D/Full` (checked against `H=16` analytical `97.486%` at centered midpoint), `Acc1/2/3`, `u1/2/3`, `κ3`, per-fold `β_k`, peak VRAM, and latency.
- **Primary Endpoints & Failure Conditions**:
  - **Q1 Pass**: On `VGGT-L_LearnedAttn`, `3-Way` eliminates `β=100` cap on `>= 3/4` folds, shifts `calMid` into `[0.20, 0.29]`, and beats `2-Way` on `calMid Full − Static` by `>= +0.015 nat` with `3-Way` `calMid Full − Static` `95% CI > 0` AND `Full − BestFixedEval > 0`.
  - **Q2 Pass**: `QualityGate_3Way` on `DINOv2-B` maintains `u1 == Frozen_FA u1` (`0` collapse!) and achieves `u3 > Frozen_FA u3` (`>= +0.01 nat`) or cleanly documents exact null effect (`QualityGate ≈ FA`).
  - **Q3 Pass**: `COIL→ALOI` zero-shot head beats `Frozen_FA` on `ALOI-CALIB` `u3` with `95% CI > 0` without seeing any `ALOI` object during head training; failure narrows learned fusion claims to in-domain training only.

---

## 3. Auxiliary Track (~20%): `R51-V1` — Unified-Cohort `VAR-d16` End-to-End `UEP-Hybrid` (`CRC-16 Polar` + Soft `MAP/MMSE`) & Discrete `Joint-MAP + PCA-2opt` Confirmation

### Decisive Go/No-Go Question
In `R50-V1`, coarse-prefix `CRC-16 Polar-SCL` crushed uncoded soft `MMSE + PCA-2opt` in Regime B (`+17.2` to `+43.8 pp`, `p <= 4.7e-4`), yet stopped at `62.5%` at `+2.0 dB` (vs `73.4%` Noise-Free `s1–6`) because `0` bits were sent for Scale-6; meanwhile in Regime A (`0 dB`), exploratory discrete `A3 Joint-MAP` beat `A1 Hard` (`+10.2 pp, p=0.0072`) while continuous `A5 MMSE+PCA2opt` tied `Prior_Only` despite winning `LPIPS`.
1. **Regime B (`1,092` exact BPSK uses, including explicitly billed 12-bit repeated mode header)**: At `+1.0 dB` and `+2.0 dB`, can **`UEP-Hybrid` (`12` hdr + `CRC-16 Polar` on `s1–5` + remaining uses for uncoded `PCA-2opt` Soft `Joint-MAP` or `Joint-MMSE` on highest-entropy `s6` tokens)** beat BOTH pure coarse `UEP-Polar s1–5` (`H1`) AND all-digital joint `Polar(1080, s1–5 + s6sub15, CRC-16)` (`H2`) on `YN_pair` and `LPIPS`, avoiding `H2`'s digital cliff?
2. **Regime A (`432` exact BPSK uses, error-free `s1–5`)**: On a **100% brand-new single-rule clean non-holdout `COCO2017` cohort (`N=128`, `0/3,057` hist, `0/128` reserved confirm, `0/80` R25, `0/128` R50)**, does **Discrete `Joint-MAP + PCA-2opt`** outperform `Hard-Native`, `Joint-MMSE + PCA-2opt`, and **`CRC-16 Polar(432, 240+16, R=0.593)` (20 tokens, `0` undetected errors!)** on `YN_pair` (testing the Manifold-Preservation vs Continuous-Blur hypothesis)?

### Protocol, Exact Accounting & Failure Conditions
- **Unified Clean Cohort**: `N = 128` strictly brand-new single-rule `COCO2017 val2017` photos drawn from the `1,173` eligible clean pool (`0` overlap with `3,057` hist, `128` reserved confirm, `80` R25, and `128` R50-V1!), with deferred post-selection SHA-256 verification and strict `>0.5` + `>=0.5` tie reporting.
- **Exact Telemetry**: Every coded arm logs `crc_pass`, `payload_exact`, `undetected_err`, `fallback_used`, and `header_ok` (`12`-bit majority-voted mode header billed inside `1,092` uses — NEVER free!).
- **Primary Endpoints & Failure Conditions**:
  - **Hybrid Win**: `H3/H4` beats `H1 (UEP Polar s1–5)` on `LPIPS` (`95% CI < 0`) and/or `YN_pair` (`>= +4.0 pp`) at `+2.0 dB` while beating `H2 (All-Digital s1–5+s6sub15)` cleanly at `+1.0 dB` (graceful degradation vs digital cliff). If `H2` dominates at `+2.0 dB` AND `H1` dominates at `0/+1 dB`, narrow claims honestly to pure adaptive digital `UEP-Polar`.
  - **Discrete-MAP Confirmation**: Confirm or falsify `Joint-MAP (+ PCA-2opt)` vs `Hard-Native` and `Joint-MMSE + PCA-2opt` on `YN_pair` with Holm correction across pre-registered primary contrasts on this strictly independent `N=128` cohort.
