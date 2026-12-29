# Separately Attributed Forensic Audit Amendment — `R45-C1`

- **Amendment Date**: `2026-12-29`
- **Superseding Source**: Independent Cross-Model Hostile Forensic Audit [R45_audit_codex.md](../../rounds/R45/reviews/R45_audit_codex.md) (`gpt-6.3-astra --read-only --ephemeral --effort xhigh`)
- **Original Unmodified Raw Artifacts**: Preserved 100% untouched (`sha256_ledger.json` `12/12` digests verified; supervisor receipt chain `3/3` links verified; `180/180` two-axis CSV rows & `42/42` decomposition cells arithmetically reproduced to `<= 4.44e-15`).
- **Binding Amended Verdict**: **`INVALID_BUG_FOUND`** (for `R45-C1`) ｜ **`NO-GO — KEEP ALOI-CONFIRM 100% SEALED`** (for `R46`)

---

## 1. P0 Invalidation Ground — `fixed_beta1` Literal `1.0` Implementation Bug

- **Root Cause**: `run_r45_c1.py` line 406 implemented `fixed_beta1` as literal inverse temperature `(1.0, 1.0, 1.0)` instead of R28's registered fixed singleton-temperature control `betas_fixed = {1: b1, 2: b1, 3: b1}` (where fitted singleton $\hat\beta_1 \in [6.543, 19.036]$ across `L2/L3/M1`, `r45_betas.csv`). Consequently, all `36,000/36,000` singleton utility comparisons between `fixed_beta1` and `subset_beta` disagreed (max discrepancy `3.801 nat`, whereas R28 requires exact equality on singletons).
- **Withdrawn Claims**:
  1. All **90 `fixed_beta1` rows** of `r45_aloi_calib_twoaxis.csv` (reclassified as unit-temperature diagnostic rows, NOT R28 registered fixed-temperature controls);
  2. All **3 rows** of `r45_aloi_calib_decomp.csv` as R28 3-way mechanism decompositions, along with the claimed replication of COIL's $J = -0.1908$ and the claim that geometric alignment alone fails to suppress $\kappa_3$;
  3. The combined `179/180` hit rate as evidence of a fully R28-compliant run (valid `subset_beta` portion is **`89/90 = 98.89%`** across `70` distinct configurations after removing duplicated pair-mode rows).

## 2. Preserved `ALOI-CALIB`-Only Diagnostic Evidence (Unaffected by `fixed_beta1` Bug)

1. **`R28-S2` Operating-Point Selection (PASS, `<= 2.78e-17`)**: `ALOI-CALIB L2` (`5,972/36,000 = 0.165889`, gap `0.000972` from `a_ref = 6007/36000`) uniquely qualifies inside `[3307/36000, 8707/36000]`. (`M1` seed 2401 exact rate is `171/7200 = 0.02375`.)
2. **Subset-Calibrated `L2` Diagnostics (Within-CALIB, Same-Object, View-Disjoint)**:
   - Cal-selected route `strong_rx_fa_cp = FFCFFCC` wins aggregate `eval` over the alternative pure receiver on all `7/7` masks (though at individual-object level it loses on `32–52/100` objects depending on mask — population-selected, not an object oracle).
   - At `L2 subset_beta FFCFFCC 110 w=0.20` (where `w=0.20` is COIL-informed from R43 while route `FFCFFCC` & pair `110` were selected on `ALOI-CALIB` cal views): `Full − Static = +0.008065 [+0.003131, +0.012924]`, `Full − Six = +0.002639 [+0.001747, +0.003525]`, `D = +0.007880` (`97.71%` of `Full`; paired linear retention margin $\Delta_D - 0.95\Delta_{\rm Full}$ 95% CI `[+0.000150, +0.000287] > 0`).
3. **Host-PID External GPU Monitoring (Repairs R32 P0 Defect, Scope Narrowed)**: `953/953` positive `nvidia-smi` samples on host PID `2720740` (`min 414 MiB`, `max 5,426 MiB <= 16,384 MiB`, `0` `UNKNOWN`, corroborated by exact `1,182 → 414 = 768 MiB` handshake drop). Scope narrowed: startup before `83.82 s` was unmonitored, sampling interval averaged `1.088 s` (`max 3.176 s`), and post-exit snapshot was asserted rather than dumped raw.
4. **Custody & Isolation (`ALOI-CONFIRM` Remains Sealed)**: `14,444` `external_open_audit.log` lines (`14,400` CALIB PNG opens = exact `2×` per each of `7,200` CALIB PNGs + `44` library/ckpt/manifest/output opens; `0` `CONFIRM`/`DENIED`/`BLOCKED`). Scope narrowed: cached R32 CLS path was absent from substring-filtered open log, so absolute universal proof of zero contact with all historical holdouts is withheld while confirming zero evidence of `ALOI-CONFIRM` access.

## 3. Additional Mandatory Disclosures & Corrections

1. **Omitted `strong_rx (101) w=0.20` Sensitivity (Material!)**: Independently recomputed by `R45-AUDIT` from `aloi_calib_r28proto_per_object.npz` — `L2 subset_beta FFCFFCC 101 w=0.20` yields `Full − Static = +0.008115 [-0.001153, +0.017436]` (**95% CI crosses 0**, unlike cal-selected `110`'s `[+0.003131, +0.012924]`), while `Full − Six = +0.002641 [+0.001685, +0.003605]` remains positive. Must be reported alongside `110` in all future evaluations.
2. **Abandoned 50/50 Object Split Disclosed**: R44's advisor report proposed a 50/50 object split inside `ALOI-CALIB`; `R45-C1` instead used same-object, view-disjoint `0::3 / 1::3 / 2::3` splitting matching `R28`. Object-split sensitivity in `R45-AUDIT` shows route sensitivity (`first 50 -> FFFFFFC`, `second 50 -> FFCFCCC`). Object-disjoint external confirmation remains **`NOT_RUN`**.
3. **Deep-Degradation & `rho*` Corrections**:
   - Contrary to line 50 of `REPORT.md`, within `subset_beta` strictly positive `Full − Static` CIs also occur on `L3 FA 110/101` (`w=0.15, 0.16, 0.20`) and `M1 FA 110` (`0.15, 0.16`) / `101` (`0.15`: `+0.000811 [+0.000014, +0.001591]`); `strong_rx` has `0/20` strictly positive CIs on `L3/M1`.
   - `interleave_rho_star` had floating-point endpoint jitter on `76` `Full == Static` tied rows (`56` blank, `20` `~1.0`); `REPORT.md` lines 39–40 wrote `(1.0)` where CSV was blank.
   - `D/Full` is not universally `<= 1` (`M1 CP 110 w=0.15` gives `1.0043`).
   - Production preprocessing was hybrid **canonical HF-FP32 clean gallery + Torch bicubic FP32 degraded queries** (not 100% HF-PIL end-to-end).
4. **Budget Cap Overrun Disclosed**: Pre-run local `QUEUE.json` listed `R45-C1` cap `15.0 min`, while `supervisor_r45_c1.py` ran with a `20.0 min` cap and consumed **`18.6945` GPU-min** (plus `9.0167` GPU-min superseded = **`27.7112` GPU-min**; combined with `R45-V1` `3.6904` GPU-min = **`31.4015` GPU-min = `0.5234` GPU-h**, updating cumulative rolling window to **`2.4898 / 6.00` A800 GPU-h**).
5. **Action Plan (`R46-C1`, `ALOI-CONFIRM` Remains 100% Sealed)**: Next round (`R46`) will execute a **prospectively authorized `ALOI-CALIB`-only remediation run (`R46-C1`)** fixing `fixed_beta1 = {1:b1, 2:b1, 3:b1}`, asserting singleton equality `<= 1e-12`, exporting beta fit residuals/objectives + `101` & `110` rows + deterministic `rho*` + 50/50 object sensitivity + raw post-exit GPU snapshot, AND locking the complete unambiguous two-track preregistration (original R28 Gates A/B/C + exact conjunctive new Two-Axis track) for independent `xhigh` pre-unseal audit BEFORE any `R47` `ALOI-CONFIRM` run.
