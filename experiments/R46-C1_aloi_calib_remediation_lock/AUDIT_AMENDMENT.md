# R46-C1 Independent Audit Amendment (`R46-AUDIT` `PASS_WITH_AMENDMENTS`)

- **Audit Reference**: [`rounds/R46/reviews/R46_audit_codex.md`](../../rounds/R46/reviews/R46_audit_codex.md) (`agy-codex --read-only --ephemeral --effort xhigh`, 18m32s; `15/15` ledger files + both 4-entry supervisor receipt chains + all `108,000` singleton checks + all `60` raw-score `L2` beta refits + all `120` 50/50 raw-score beta refits + all `270` two-axis rows + all `3` decompositions + all `80` 50/50 rows + all `576,000` paired interleaver slots independently verified!).
- **Integrity Policy**: Original `REPORT.md`, `PREREGISTRATION_R47_ALOI_CONFIRM.md`, and `sha256_ledger.json` are preserved verbatim untouched; this attributed amendment supersedes the specific prose/transcription items listed in `R46-AUDIT` §12 and records the binding **`NO-GO`** pre-unseal disposition for `R47`.

---

## 1. Mandatory Precision & Scope Amendments (`R46-AUDIT` §12)

1. **Monitoring & Open-Logging Scope (`REPORT.md:6–11`)**:
   - External periodic `nvidia-smi` sampling on bound host PID `454636` begins post-handshake at **`88.99 s`** (`1,397/1,397` positive samples, `0` zero, `0` `UNKNOWN`, max inter-sample gap `2.7326 s`, peak `5,878.0 MiB`; `supervisor_r46_c1.py` enforces `MAX_ALLOWED_GAP_S = 10.0 s` and `NVSMI_TIMEOUT_S = 8.0 s`, superseding the stale `5.0 s` comment in the script header). Continuous zero-gap hardware peak certification is not claimed.
   - `external_open_audit.log` (`7,250` lines = exact `7,200` single-read CALIB PNG opens in manifest order + `50` non-PNG opens; `0` `CONFIRM`/`DENIED`/`BLOCKED`) reflects selective path-substring interception by `open_audit.so` (which does not log paths like `s3_calib_hf_fp32_cls.npy` or `r46_c1_raw_scores`), so absolute proof of every filesystem syscall is not claimed.
2. **Exact Cumulative Compute Accounting (`REPORT.md:20–23`)**:
   - Itemized pre-R46 queue charges sum to `149.3828` GPU-min; adding `R46-C1` Attempt 0 (`15.043359` min) + Attempt 1 (`14.819788` min) = `29.863147` GPU-min yields exact **`179.245947 / 360` GPU-min = `2.9874 / 6.00` A800 GPU-hours** (`3.0126` GPU-h / `50.21%` remaining). The report's `2.9875` reflected intermediate rounding. Local `QUEUE.json` is updated accordingly.
3. **Beta CSV Row Count & All-Interior Maximum Gradient (`REPORT.md:29, 35, 121`)**:
   - `r46_betas.csv` contains **`870` rows** (`840` `INTERIOR_CONVERGED` + `30` `FIXED_OUTER_GAMMA_1`, including `180` base fixed-temperature singleton records repeating `b1`).
   - While the 4 base receivers' maximum interior stationarity residual is `2.337e-15`, the maximum across **all `840` interior CSV records** (including `log_opinion_pool`, `late_probability`, and `codec_int8`) is **`7.0738e-14`** (`L2`, seed `2402`, `late_probability`, subset size `2`), still well below `1e-8`.
4. **In-Process Disk Self-Replay Scope (`REPORT.md:38`)**:
   - The `0.000e+00` built-in self-replay verifies exact agreement when reloading the saved float64 NPZs and recomputing the selected floating-point table fields in memory; it does not re-parse every serialized CSV/JSON cell, discrete decision, raw beta refit, or packet byte stream. Full standalone disk replay is deferred to `R47-QUAL` (Patch 15–16).
5. **Gate B Mechanism Claim Calibration (`REPORT.md:63`)**:
   - On `ALOI-CALIB L2`, ordered geometric pose alignment (`A = +0.1240 [+0.0617, +0.2112]`) is the largest **observed point estimate**, NOT a statistically established dominance over `R` or `B` (paired 95% CIs: `A − R ∈ [-0.0252, +0.1489]`, `A − B ∈ [-0.1018, +0.2247]`).
   - Registered `J = B' − B = -0.0943 [-0.1519, -0.0005]` measures **order-dependent path interaction** across the full decomposition path (not uniquely identified as an alignment-only causal interaction); its upper 95% CI endpoint sits `0.000477` below zero.
6. **Gate C Byte-Level Verification vs Numerical Trace Scope (`REPORT.md:71–74`)**:
   - Accurate wording: *"All five seeds passed in-process `784 B/pkt` INT8 packet round-trip checks (`0.0` byte error) and `6,144 B` FP32 metadata round-trips; `60` bursts (`1,440` paired wire slots = `0.25%`) on seed `2401` received explicit byte-level erased interleaver decode verification (`max_err = 2.04e-14`); all `576,000` paired slots were numerically evaluated from mask-indexed utilities and independently reconstructed from the saved trace archive (`lambda_lat* = +0.08519 [+0.08229, +0.08827]`)."*
7. **Correlated Grid Hits, Multi-Root Degeneracy & Reduction-Order Tie Rule (`REPORT.md:81–82`)**:
   - `267 / 270` (`132 / 135` `subset_beta`, `135 / 135` `fixed_beta1`) is a correlated within-CALIB grid agreement rate across 100 shared objects. The unique `DEGENERATE_MULTI` row (`L3 subset_beta common_pose 101 w=0.25`) has two roots `0.935549` and `0.950395` (CSV retains the larger root and flags `DEGENERATE_MULTI`). Future `is_cal_opt_pair` tie resolution will use an explicit tolerance-aware deterministic rule (eliminating the `2.78e-17` reduction-order flip on 20 L3 rows).
8. **Object-Disjoint 50/50 Sensitivity Scope & Adverse Frozen `101` Disclosure (`REPORT.md:99–114`)**:
   - Distinguish the `refit_beta_and_route_on_cal50` arm (truly refitting betas & route on 50 cal objects; note `even50->odd50` retains `94.02% < 95%` of Full) from the `refit_beta_fixed_FFCFFCC` arm (which refits betas on 50 objects while retaining the globally calibrated 100-object `FFCFFCC` route).
   - Explicitly add the adverse frozen-route `101` sensitivity row (`last50->first50`, `w=0.20`): **`Full − Static 95% CI = [-0.00364, +0.02428]`, `Full − Six 95% CI = [-0.00037, +0.00734]`** (losing both positive lower bounds).
9. **Consistent Display Rounding (`REPORT.md:89, 93–97`)**:
   - Exact CSV values rounded consistently to 4 decimals / 2-decimal %: Line 89 `D/Full = 96.63%`; Line 93 `D/Full = 97.71%`; Line 94 `rho* = 0.9420`; Line 95 `rho* = 0.9708`; Line 96 `rho* = 0.9422`; Line 97 `D/Full = 95.80%`, `rho* = 0.9576`.

---

## 2. Binding Pre-Unseal Disposition (`R47 ALOI-CONFIRM` = `NO-GO`)

`ALOI-CONFIRM` remains **100% SEALED**. `R46-AUDIT` issued `NO-GO` on the prose-only `PREREGISTRATION_R47_ALOI_CONFIRM.md` and enumerated **16 exact line-level patches** (§25), including a confirmation-specific `open_audit_confirm.c` (since `R32`'s `open_audit.so` denies `ALOI_CONFIRM`!), complete R28 Track 1 preservation & total 7-branch decision table, exact `S5` lossless storage/standalone disk replay, and **synthetic-fixture executable qualification (`Patch 16`)**. Round 47 (`R47-QUAL`, `0.0` GPU-min) will build and qualify all 16 patches before any fresh independent `xhigh` pre-unseal audit authorizes unsealing `ALOI-CONFIRM`.
