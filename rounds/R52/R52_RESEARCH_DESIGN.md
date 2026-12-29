# Round 52 Research Design (`Instance C New Mission R10` + 13th Advisor Report `R49–R52`)

- **Round / Instance**: Round 52 (`Instance C New Mission R10`) | Task `semcom-research-lead` | Branch `explore/semcom-lead-20261227`
- **GPU Budget Cap**: `<= 22.0` A800 GPU-min (`~6.0` GPU-min for `R52-C1` + `~14.0` GPU-min for `R52-V1`) out of `47.9150` GPU-min remaining in the rolling `360.0` GPU-min (`6.00` GPU-h) window (preserving `~25+` GPU-min safety margin).
- **Holdout Isolation Contract**: **ZERO access** to `ALOI-CONFIRM` (`0/1` sealed), **ZERO access** to `COCO2017` `128` locked reserved confirmation photos (`0/128` sealed), and **ZERO access** to all `18/18` historical locked holdouts.

---

## 1. Main Track (~80%): `R52-C1` — Unbounded `β_cap` Robustness & Direct Raw-Score Prototype-Attraction Forensics

### Decisive Questions (Closing `R51-AUDIT-C1` `P1-02` & `P1-03`)
1. **Unbounded Inverse-Temperature Sweep (`β_cap ∈ {50, 100, 300, 1000, 5000}`)**: In `R51-C1`, `71/96` `VGGT-DINOv2-L` calibration fits hit `β = 100`. When we remove the `β = 100` cap (`0/12` fits saturated at `β_cap = 5000`), do (a) `VGGT-L` `LearnedAttn_COILtoALOI` & `LearnedAttn_3Way` retain their `u3` and `Full − Static` advantages over `Frozen_FA`, AND (b) does the **`QualityGate` vs `LearnedAttn` two-mechanism switching-geometry bifurcation** (`ΔK`, `Δwidth`, `Δw_mid`, `Δ(Full − Six)`) hold unchanged across `β_cap ∈ {50, 100, 300, 1000, 5000}`?
2. **Direct Raw-Score Prototype-Attraction Forensics (`P1-02`)**: Directly measure on raw 100-class cosine score matrices of `eval` queries:
   - Fraction of wrong top-1 predictions landing in the `50` head-training classes (`train_idx`) vs the `50` non-training classes (`cal_idx ∪ eval_idx`, null expectation = `50%`).
   - Mean cosine bias `E[max_{c ∈ train50} s_c − max_{c ∈ unseen50} s_c]`, mean true-class rank (`1..100`), and exact counterfactual accuracy if inference scores are restricted to unseen classes or mean-centered per class on `cal_idx`!
   - **Falsifiable Prediction**: On `DINOv2-B_LearnedAttn_3Way` (`Acc3 = 3.52%`, `u3 = +1.176`), `> 90%` of wrong top-1 predictions will land in `train_idx` (positive `train − unseen` cosine shift), whereas on `DINOv2-B_LearnedAttn_COILtoALOI` (`Acc3 = 23.71%`), wrong predictions will split near `~50%` (zero systematic bias toward ALOI `train_idx`)!

### Protocol & Artifacts
- Evaluates `10` surgical receivers (`DINOv2-B` & `VGGT-DINOv2-L` × `{Frozen_FA, QualityGate_3Way, QualityGate_COILtoALOI, LearnedAttn_3Way, LearnedAttn_COILtoALOI}`) on the exact `R51-C1` 4-fold rotating `50 Tr / 25 Cal / 25 Ev` `ALOI-CALIB` split + `COIL-100` cross-domain heads using `exact_policy_core_v2.py` + verified pure-integer policy solver.
- Persists lossless per-object utilities `u_eval_obj_8` & `u_cal_folds_8` for ALL `10 × 5 = 50` `(receiver, β_cap)` combinations, exact `betas`, exact `R51-C1` `β_cap=100` parity verification, AND complete raw-score forensic tables (`r52_c1_prototype_forensics.csv`, `r52_c1_beta_sweep.csv`, `r52_c1_summary.json`).

---

## 2. Auxiliary Track (~20%): `R52-V1` — True Blind-Routed Unambiguous 3-Bit-Header Adaptive `VAR-d16` Receiver & Missing `AllDig_Joint` Baseline

### Decisive Questions (Closing `R51-AUDIT-V1` `F1, F3, F4, F7, F8`)
1. **True Self-Identifying Blind Adaptive Receiver (`Adaptive_Blind_UEP`)**:
   - Fixes `F1` completely: transmits an **unambiguous 3-bit physical mode header repeated 6× (`18` exact BPSK uses)** encoding `5` distinct modes (`000=s1..4`, `001=s1..5`, `010=Hybrid P918+SoftMAP13`, `011=AllDig_Joint1074(s1..5+s6sub15)`, `100=Uncoded SeqMMSE`), leaving **`1,074` exact payload uses (`18 + 1,074 = 1,092` total)**.
   - Fixes `F3` completely: the blind receiver function `blind_decode_frame(y_hdr, y_pay, sigma)` takes **ONLY received noisy floats `(y_hdr, y_pay)` and `sigma`** — **ZERO `mode_id`, ZERO `gt_tokens`, ZERO cached exact-prefix shortcuts!** It decodes `mode_hat ∈ {0..7}` from `y_hdr` and blindly routes the payload decoder strictly by `mode_hat`.
   - Across `SNR ∈ {-2.0, 0.0, +1.0, +2.0} dB` on **`N = 128` strictly brand-new single-rule clean `COCO2017` photos (`R52_UNIFIED_FRESH128`, `0` overlap with `3,057` hist, `128` confirm, `80` R25, `128` R50, AND `128` R51!)**, compare:
     1. **`Adaptive_Blind_UEP`** (TX picks `mode 0` @ `−2 dB`, `mode 1` @ `0/+1 dB`, `mode 2` @ `+2 dB`; RX decodes blindly!)
     2. **`Fixed_M0_Polar1074_s1to4`** (`R = 376/1074 = 0.350`, strong low-SNR fixed baseline)
     3. **`Fixed_M1_Polar1074_s1to5`** (`R = 676/1074 = 0.629`, mid-SNR fixed baseline)
     4. **`Fixed_M2_Hybrid_P918_SoftMAP13`** (`918` Polar `s1–5` + `156` soft MAP `s6`)
     5. **`Fixed_M3_AllDig_Joint1074_s15s6sub15`** (`1,074` single-block joint `CRC-16 Polar(1074, 840+16, R=0.797)` — the missing `NOT_RUN` baseline from `R51-AUDIT-V1 F7`!)
     6. **`Fixed_M4_Uncoded_SeqMMSE_PCA2opt`** (`1,092` uncoded sequential soft MMSE — end-to-end uncoded baseline!)
2. **Eliminate `F4` Evaluator Batch-Size Jitter**: Evaluate EVERY image arm AND anchor at ONE UNIFORM FIXED BATCH SIZE (`batch_size = 9` or `batch_size = 1` — wait: `batch_size = 3` cleanly divides `3` anchors AND `6` active arms per SNR (`2` chunks of `3`) -> **EXACT SAME `batch_size = 3` FOR EVERY SINGLE ANCHOR AND ACTIVE ARM**, guaranteeing `0.000000000` batch-size jitter!!).

### Failure Conditions
- If `Adaptive_Blind_UEP` suffers header misrouting at `−2 dB` (let's verify 6-rep 3-bit header error rate at `−2 dB` on CPU first — at `−2 dB`, 6-rep gives `SNR_eff = +5.8 dB`, `BER = Q(sqrt(2*6*0.631)) = Q(2.75) = 0.30%`, so 3-bit header error is `~0.9%` — totally realistic and honestly measured!) or fails to beat the best single fixed arm across the 4-SNR average (`Holm`-adjusted across all pre-registered contrasts), narrow claims honestly!
