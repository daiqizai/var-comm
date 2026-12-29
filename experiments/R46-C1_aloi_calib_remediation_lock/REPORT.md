# R46-C1: ALOI-CALIB Remediation, Complete R28 Gate A/B/C & Two-Axis Verification (`ALOI-CONFIRM` 100% Sealed)

## 1. Executive Summary & Remediation Disposition

- **Verdict (Pending Independent `R46-AUDIT` `xhigh`)**: **`VALID_SUPERVISED_REMEDIATION`** (`child_returncode = 0`, `self_replay_max_err = 0.000e+00`, `108,000 / 108,000` singleton utility invariants exact to `0.000e+00`).
- **ALOI-CONFIRM Custody**: **`0` opens (`ALOI-CONFIRM` 100% sealed)** inside `unshare -m -n` + RO tmpfs overmounts + `LD_PRELOAD open_audit.so` (`7,250` logged opens = exact `7,200` single-read CALIB PNG opens + `50` non-PNG opens; `0` `CONFIRM` / `DENIED` / `BLOCKED`).
- **Hardened External GPU Monitoring (`supervisor_r46_c1.py`)**:
  - Bound source & custody SHA-256 digests (`supervisor_r46_c1.py`, `run_r46_c1.py`, `open_audit.so`, `aloi_calib_manifest.json`) in genesis receipt;
  - Verified two-phase Host-PID handshake (`PID 454636`: spike `1,182 MiB` -> release `414 MiB`, exact **`-768.0 MiB` drop** before model load at `93.61 s`);
  - Periodic `0.5 s` external `nvidia-smi` sampling: **`1,397 / 1,397` positive samples**, `0` zero, `0` `UNKNOWN`, max inter-sample gap **`2.7326 s`**, observed external peak **`5,878.0 MiB`** (`<= 16,384 MiB`), in-process peak `4.012 GiB` allocated / `5.248 GiB` reserved (`<= 16.0 GiB` asserted per seed), and raw post-exit `snap_after_host_pids` proving clean PID disappearance.
  - *Scope precision*: This certifies verified periodic external monitoring (`0.5 s` cadence, `2.73 s` worst-case gap) from post-handshake (`46 s`–`93 s` startup) through exit, NOT continuous zero-gap hardware profiling.
- **Preprocessing Parity (Hard Abort Gate `>= 0.995` Passed Across All 4 Dual-Reference Tests)**:
  - Production pipeline is explicitly **hybrid canonical HF-FP32 clean gallery (`r32_c1_outputs/s3_calib_hf_fp32_cls.npy`) + Torch bicubic FP32 degraded queries (TF32 OFF, ZERO BF16)**.
  - Clean gallery (64 stratified imgs): `min_cos = 0.9999999`, `mean = 1.0000000`.
  - Degraded 64-img parity vs **BOTH** `HF-PIL-uint8` AND `HF-Continuous-FP32` (`do_rescale=False`):
    - `L2` (`seed 240102`): `HF-PIL min = 0.999112` | `HF-ContFP32 min = 0.996525` `[PASS]`
    - `L3` (`seed 240103`): `HF-PIL min = 0.999429` | `HF-ContFP32 min = 0.997649` `[PASS]`
    - `M1` (`seed 240100`): `HF-PIL min = 0.998969` | `HF-ContFP32 min = 0.996875` `[PASS]`
    - `M1_r32seed240102` (`seed 240102`): `HF-PIL min = 0.999370` | `HF-ContFP32 min = 0.995864` `[PASS]`
- **Honest Compute Accounting (All Attempts Charged, Prospectively Authorized in `QUEUE.json`)**:
  - Attempt 0 (archived in `attempt0_archive/`, honestly charged in `failed_compute_charge.json`): `902.602 s` (`15.0434` GPU-min) — all 15 GPU seeds succeeded cleanly; exited in post-processing due to ineligible `M1/L3` bootstrap `b_u1 <= 0` assertion + 2 transient 3.0 s `nvidia-smi` timeouts.
  - Attempt 1 (official clean `VALID_SUPERVISED_REMEDIATION`, prospectively authorized cap `20.0` GPU-min / `1,200 s`): **`889.187 s` (`14.8198` GPU-min)**.
  - Combined `R46-C1` total: **`29.8632` GPU-min (`0.4977` GPU-h)** `<= 36.0` GPU-min prospective combined cap. Cumulative R1–R46 (`+0.0` GPU-min `R46-V0`): **`2.9875 / 6.00` A800 GPU-hours (`179.25 / 360` GPU-min, `50.2%` remaining)**.

---

## 2. P0 Remediation Proof (`fixed_beta1 = {1: b1, 2: b1, 3: b1}`) & Invariants

All 4 base receivers (`feature_avg`, `common_pose`, `wrong_pose`, `indep_pose`) across all 3 levels × 5 seeds × 3 spacings (`60`, `0_D`, `0_I`) use exact fitted singleton beta `{1: b1, 2: b1, 3: b1}` for `fixed_beta1` (and `{1: b1, 2: b2, 3: b3}` for `subset_beta`), while `log_opinion_pool` and `late_probability` follow exact R28 outer `gamma=1.0` vs fitted `gamma_k` (`r46_betas.csv`, `840` optimization records; raw `L2 60°` calibration scores saved to private audit cache with SHA-256 digests in `r46_summary.json` for independent `brentq` refitting):

| Hard Invariant | Measured Value | Threshold | Status |
|---|---:|---:|---|
| `max|u_fixed_singleton - u_subset_singleton|` (`108,000` checks) | **`0.000e+00`** | `<= 1e-12` | **PASS** |
| `max|acc_fixed - acc_subset|` (all masks, cal & eval) | **`0.000e+00`** | `== 0.0` | **PASS** |
| `max|grad_at_beta|` (all interior `brentq` fits) | **`2.337e-15`** | `<= 1e-8` | **PASS** |
| `0_D` `feature_avg` prediction / score / `|kappa3 - 1|` | **`0` / `4.44e-16` / `7.77e-16`** | `0` / `<=1e-13` / `<=1e-10` | **PASS** |
| `60°` `wrong_pose` vs `common_pose` min max-abs-diff | **`0.08108`** | `> 1e-3` | **PASS** |
| Fresh disk self-replay across all CSV & JSON tables | **`0.000e+00`** | `<= 1e-12` | **PASS** |

---

## 3. R28 Amendment S2 Operating-Point Lock (`L2` Uniquely Eligible)

| Optical Level | Seed 2401..2405 `Acc1` | 5-Seed Mean `Acc1` (Exact / `36,000`) | `|Acc1 - 6007/36000|` | Eligible `[3307/36000, 8707/36000]` |
|---|---|---:|---:|---|
| **`L2`** (Locked Primary) | `0.16569, 0.17042, 0.16500, 0.16250, 0.16583` | **`0.165889` (`5,972.0 / 36,000`)** | **`0.000972`** | **YES (Unique)** |
| `L3` | `0.05639, 0.05708, 0.05708, 0.05764, 0.05958` | `0.057556` (`2,072.0 / 36,000`) | `0.109306` | NO |
| `M1` | `0.02375, 0.02431, 0.02347, 0.02278, 0.02444` | `0.023750` (`855.0 / 36,000`) | `0.143111` | NO |

---

## 4. Corrected R28 Three-Path Mechanism Decomposition & Gate A/B/C (`ALOI-CALIB`, `20,000` PCG64(`20261229`) Draws)

### 4.1 Corrected R28 Gate B (`r46_aloi_calib_decomp.csv`, `r46_gate_a_b_c.json`)
Fixing `fixed_beta1 = {1: b1, 2: b1, 3: b1}` **completely reverses** R45's invalid diagnosis (which had falsely produced `R < 0` and attributed 107% of suppression to `B`):

| Level | `k_I0` | `k_W0` | `k_C0` | `k_C1` | `T` [95% CI] | `R` [95% CI] | `A` [95% CI] | `B` [95% CI] | `B'` / `R'` / `A'` | `J = B' - B` [95% CI] | `|FA1|-|C1|` | `T-T_0D` / `T-T_0I` | R28 Gate B Class |
|---|---:|---:|---:|---:|---|---|---|---|---|---|---:|---|---|
| **`L2`** | `+0.8655` | `+0.8010` | `+0.6770` | `+0.5728` | **`+0.2927` `[+0.1662, +0.4110]`** | `+0.0645` `[-0.0108, +0.1598]` | **`+0.1240` `[+0.0617, +0.2112]`** | `+0.1042` `[-0.0353, +0.1866]` | `+0.0099 / +0.0807 / +0.2021` | **`-0.0943` `[-0.1519, -0.0005]`** | **`+0.2488`** `[+0.1333, +0.3744]` | **`+0.2927` / `+0.3049`** | **`SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED`** (`6/8` pass; `R,B` pos pt, CI straddles `0`) |
| `L3` | `+0.8949` | `+0.8393` | `+0.7145` | `+0.6247` | `+0.2702` *(1 nonpos `u1`)* | `+0.0556` | `+0.1247` | `+0.0899` | `+0.0073 / +0.0665 / +0.1964` | `-0.0826` | `+0.2516` | `+0.2702 / +0.2804` | `NORM_BOOT_UNDEFINED_NONPOS_U1_1` |
| `M1` | `+0.9089` | `+0.8770` | `+0.7862` | `+0.7334` | `+0.1755` *(283 nonpos `u1`)* | `+0.0320` | `+0.0908` | `+0.0528` | `+0.0041 / +0.0362 / +0.1352` | `-0.0487` | `+0.1953` | `+0.1755 / +0.1858` | `NORM_BOOT_UNDEFINED_NONPOS_U1_283` |

**Key Scientific Finding**: On `ALOI-CALIB L2`, geometric pose alignment (`A = +0.1240 [+0.0617, +0.2112]`, `42.4%` of `T`; reversed `A' = +0.2021 [+0.1304, +0.2780]`, `69.0%` of `T`) is the **largest** ordered contributor to `kappa3` suppression, with strictly negative alignment–recalibration synergy (`J = -0.0943 [-0.1519, -0.0005]`), while `R` (`+0.0645`) and `B` (`+0.1042`) are positive in point estimate across all three optical levels (`L2, L3, M1`) but have 95% CIs narrowly crossing zero on `N = 100` objects at `L2`. Note that on ineligible ultra-low-SNR levels (`L3` `5.76%`, `M1` `2.38%`), ratio-normalized bootstrap CIs have `1` and `283` non-positive `u1` draws out of `20,000` and are honestly marked undefined (whereas `L2` has `0/20,000` non-positive `u1` draws!).

### 4.2 R28 Gate A & Gate C on `ALOI-CALIB L2` (`r46_gate_a_b_c.json`)
- **Gate A (Normalized accuracy-equivalent utility `u / u1`, `H = 16`, `pair = 110`)**:
  - `r28_locked_fa_w023` (`feature_avg, w=0.23`): `F - S = +0.00000 [0, 0]`, `F - St = +0.00000`, `0/5` seeds -> **`FAIL`** (because `w=0.23` falls `0.0014` above `feature_avg`'s `[0.1259, 0.2286]` interval!).
  - `fa_w020` (`feature_avg, w=0.20`): `F - S = +0.00237 [+0.00184, +0.00293]`, `F - Q = +0.00423`, `F - St = +0.00510 [+0.00328, +0.00699]`, `5/5` seeds -> **`PASS (6/6)`**.
  - **`strong_rx_w020` (`FFCFFCC, w=0.20`)**: `F - S = +0.00328 [+0.00279, +0.00371]`, `F - Q = +0.00450`, `F - St = +0.01003 [+0.00474, +0.01479]`, `5/5` seeds -> **`PASS (6/6)`**.
  - `strong_rx_w023` (`FFCFFCC, w=0.23`): `F - S = +0.00171 [-0.00015, +0.00338]`, `F - St = +0.00322 [-0.00118, +0.00718]` -> **`FAIL`** (CI crosses zero).
- **Gate C (Real Framed `INT8` `784 B/pkt` + `6,144 B` Meta + 576,000-slot Byte-Verified Reversible `+1`-Block Interleaver)**:
  - All 5 seeds: `max_payload_err = 0.0`, `60` bursts byte-verified (`451,584` bits/burst equal wire rate), `max_clean_reversibility_abs_diff = 0.0`, `max_erased_decode_abs_diff = 2.04e-14`.
  - Fidelity `U_INT8 - U_FP32`: `r28_locked_fa_w023` = **`-0.001588 [-0.002157, -0.001178]`** (`> -0.005`, PASS); `strong_rx_w020` (INT8 also selects exact route `FFCFFCC`!) = **`-0.001578 [-0.002162, -0.001160]`** (PASS) with **`INT8 F - S = +0.003276 [+0.002780, +0.003701]`** (PASS; `r28_locked_fa_w023` INT8 `F - S = 0.0`, FAIL).
  - Reversible `+1`-block interleaver (`576,000` paired slots, 1/24 flush charged): **`lambda_lat* = +0.08519 [+0.08229, +0.08827]`** -> **`INTERLEAVING_SUPPORTED`** (26× larger than 1-block `Full - Six`).

---

## 5. Complete Two-Axis Table (All 3 Explicit Pairs `110, 101, 011`, `270` Rows) & True Object-Disjoint 50/50 Validation

### 5.1 Grid-Wide Interval Hit Rate & Deterministic `rho*` (`r46_aloi_calib_twoaxis.csv`)
- Interval membership hits (within-ALOI-CALIB, same-object, view-disjoint cal -> eval): **`267 / 270 (98.89%)`** (`132 / 135` `subset_beta`, `135 / 135` corrected `fixed_beta1`). All 3 misses are boundary-straddling `101` rows (`L3 common_pose 101 w=0.20`, `L3 strong_rx 101 w=0.25`, `M1 common_pose 101 w=0.23`); all `180 / 180` rows on `110` and `011` hit.
- Deterministic `interleave_rho_star_status` counts across all 270 rows: `165 INTERIOR`, `102 ENDPOINT_TIE_1.0`, `2 NO_CROSSING`, `1 DEGENERATE_MULTI` (`0` floating-point jitter!).
- Note on deep degradation (`L3`/`M1`): under `subset_beta`, `feature_avg` retains strictly positive `Full − Static` CIs at low weights (`L3 110/101/011 w∈{0.15,0.16,0.20}`, `M1 110/101/011 w∈{0.15,0.16}`, e.g. `M1 FA 101 w=0.15: +0.00081 [+0.00003, +0.00160]`), whereas `strong_rx` has `0` strictly positive `L3/M1` CIs.

### 5.2 Key `L2` Comparison (`subset_beta` & Corrected `fixed_beta1`, Explicit `110` AND `101`!)

| Cal Mode | Receiver (`Mask`) | Pair (`Opt?`) | `w` | Eval Interval `[w_L, w_H]` | `Full − Static` (nat) [95% CI] | `Full − Six` (nat) [95% CI] | `D/Full` | `D` 95% Linear NI Margin [95% CI] | `rho*` (`Status`) |
|---|---|---|---|---|---|---|---:|---|---|
| `subset_beta` | `feature_avg` (`FFFFFFF`) | `110` (No) | `0.20` | `[0.1259, 0.2286]` | `+0.00410 [+0.00218, +0.00622]` | `+0.00191 [+0.00119, +0.00267]` | `96.62%` | `[-0.00011, +0.00028]` | `0.9543` (`INTERIOR`) |
| `subset_beta` | `feature_avg` (`FFFFFFF`) | `110` (No) | `0.23` | `[0.1259, 0.2286]` | `+0.00000 [0.00000, 0.00000]` | `+0.00000 [0.00000, 0.00000]` | — | `[0, 0]` | `1.0` (`ENDPOINT_TIE_1.0`) |
| `subset_beta` | `common_pose` (`CCCCCCC`) | `110` (Yes) | `0.20` | `[0.2022, 0.2738]` | `+0.00000 [0.00000, 0.00000]` | `+0.00000 [0.00000, 0.00000]` | — | `[0, 0]` | `1.0` (`ENDPOINT_TIE_1.0`) |
| `subset_beta` | `common_pose` (`CCCCCCC`) | `110` (Yes) | `0.23` | `[0.2022, 0.2738]` | `+0.00379 [-0.00413, +0.01192]` | `+0.00148 [+0.00011, +0.00289]` | `98.27%` | `[-0.00014, +0.00040]` | `0.9685` (`INTERIOR`) |
| **`subset_beta`** | **`strong_rx` (`FFCFFCC`)** | **`110` (Yes)** | **`0.20`** | **`[0.1447, 0.2498]`** | **`+0.00806 [+0.00323, +0.01298]`** | **`+0.00264 [+0.00175, +0.00352]`** | **`97.70%`** | **`[+0.00015, +0.00029]`** | **`0.9344` (`INTERIOR`)** |
| `subset_beta` | `strong_rx` (`FFCFFCC`) | **`101` (No)** | `0.20` | `[0.1499, 0.2551]` | **`+0.00812 [-0.00103, +0.01743]`** | `+0.00264 [+0.00168, +0.00359]` | `97.69%` | `[+0.00015, +0.00029]` | `0.9419` (`INTERIOR`) |
| `subset_beta` | `strong_rx` (`FFCFFCC`) | `110` (Yes) | `0.23` | `[0.1447, 0.2498]` | `+0.00259 [-0.00087, +0.00610]` | `+0.00137 [-0.00011, +0.00288]` | `96.63%` | `[+0.00001, +0.00007]` | `0.9707` (`INTERIOR`) |
| `fixed_beta1` | `common_pose` (`CCCCCCC`) | `110` (Yes) | `0.20` | `[0.1508, 0.2354]` | `+0.00490 [+0.00040, +0.00930]` | `+0.00180 [+0.00132, +0.00230]` | `98.13%` | `[+0.00010, +0.00020]` | `0.9421` (`INTERIOR`) |
| `fixed_beta1` | `strong_rx` (`FFFFFFF`) | `110` (No) | `0.20` | `[0.1238, 0.2270]` | `+0.00382 [+0.00246, +0.00542]` | `+0.00182 [+0.00131, +0.00241]` | `95.79%` | `[-0.00016, +0.00024]` | `0.9575` (`INTERIOR`) |

### 5.3 True Object-Disjoint 50/50 Validation on `ALOI-CALIB L2` (`r46_aloi_calib_50_50_sensitivity.csv`)
Betas `(b1, b2, b3)`, receiver route, and policies were fit **exclusively on 50 calibration objects' `cal` views** and evaluated on the **50 completely disjoint objects' `eval` views** (100-way gallery fixed, `20,000`-draw object bootstrap on the 50 held-out objects):

| Partition (50 Cal -> 50 Disjoint Val) | Route Mode (`Mask`) | Pair | `w=0.20` `Full − Static` [95% CI] | `w=0.20` `Full − Six` [95% CI] | `D/Full` |
|---|---|---|---|---|---:|
| `first50 -> last50` | `refit_beta_and_route` (`FFFFFFC`) | `110` | **`+0.01081 [+0.00363, +0.01815]`** | **`+0.00303 [+0.00205, +0.00403]`** | `97.24%` |
| `last50 -> first50` | `refit_beta_and_route` (`FFCFCCC`) | `110` | **`+0.00950 [+0.00253, +0.01658]`** | **`+0.00324 [+0.00137, +0.00514]`** | `99.07%` |
| `even50 -> odd50` | `refit_beta_and_route` (`FFFFFFF`) | `110` | **`+0.00491 [+0.00269, +0.00728]`** | **`+0.00224 [+0.00138, +0.00315]`** | `94.01%` |
| `odd50 -> even50` | `refit_beta_and_route` (`FFCFCCC`) | `110` | **`+0.01371 [+0.00671, +0.02067]`** | **`+0.00316 [+0.00170, +0.00457]`** | `96.66%` |
| `first50 -> last50` | `refit_beta_fixed_FFCFFCC` | `110` | **`+0.01141 [+0.00634, +0.01666]`** | **`+0.00317 [+0.00204, +0.00437]`** | `97.08%` |
| `last50 -> first50` | `refit_beta_fixed_FFCFFCC` | `110` | **`+0.01056 [+0.00363, +0.01760]`** | **`+0.00365 [+0.00150, +0.00580]`** | `99.43%` |
| `even50 -> odd50` | `refit_beta_fixed_FFCFFCC` | `110` | **`+0.01025 [+0.00435, +0.01589]`** | **`+0.00320 [+0.00185, +0.00451]`** | `98.30%` |
| `odd50 -> even50` | `refit_beta_fixed_FFCFFCC` | `110` | **`+0.01126 [+0.00546, +0.01694]`** | **`+0.00275 [+0.00149, +0.00394]`** | `96.84%` |
| `last50 -> first50` *(sensitivity)* | `refit_beta_and_route` (`FFCFCCC`) | `101` | `+0.00098 [-0.00787, +0.01005]` | `+0.00257 [+0.00108, +0.00404]` | `125.50%` |

**Takeaway**: Across **all 4/4 object-disjoint 50/50 partitions** (`N=50` held-out objects each, independent betas), `pair = 110` at `w = 0.20` achieves strictly positive `L95(Full − Static) > 0` and `L95(Full − Six) > 0` under BOTH refitted route and fixed `FFCFFCC` (with `FFCFFCC` showing remarkably tight `+0.01025` to `+0.01141 nat` consistency across all 4 splits!), while `101` remains sensitive (`[-0.00787, +0.01005]` on `last50->first50`).

---

## 6. Reproducibility & Audit Artifacts

- **Lossless public float64 NPZs** (`< 2 MB` each): `aloi_calib_r46_spacing60_per_object.npz` (`1.70 MiB`), `aloi_calib_r46_controls_0D_0I_per_object.npz` (`1.07 MiB`).
- **Tables & JSONs**: `r46_aloi_calib_twoaxis.csv` (270 rows), `r46_aloi_calib_decomp.csv` (3 rows), `r46_aloi_calib_50_50_sensitivity.csv` (80 rows), `r46_betas.csv` (840 rows), `r46_gate_a_b_c.json`, `r46_summary.json`, `failed_compute_charge.json`, `supervisor_receipts.jsonl`, `external_device_monitor.jsonl`, `sha256_ledger.json`.
- **Private local audit cache** (for local `--read-only` `R46-AUDIT` raw-logit beta refit & 576,000-slot trace replay; NEVER committed to Git): `.semcom_lead_cache/r46_c1_raw_scores/{l2_60_cal_scores_seed2401..2405.npz, l2_int8_interleaver_traces.npz}` (digests bound in `r46_summary.json`).
- **Complete R47 Confirmation Lock**: See sibling document [`PREREGISTRATION_R47_ALOI_CONFIRM.md`](PREREGISTRATION_R47_ALOI_CONFIRM.md).
