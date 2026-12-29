# AUDIT AMENDMENT — `R49-QUAL3` Pre-Unseal Stop-Loss Audit (`NO-GO` — Package Preserved Unmodified; R49 Stop-Loss Rule Activated)

- **Audit Report**: [`rounds/R49/reviews/R49_qual3_audit_codex.md`](../../rounds/R49/reviews/R49_qual3_audit_codex.md) (`agy-codex`, `gpt-6.3-astra`, `--read-only --ephemeral --effort xhigh`, `17m04s`, `0.0` GPU-min)
- **Binding Verdict**: **`NO-GO`** (**`8 / 19` P0 items PASS** [`P0-01, P0-02, P0-05, P0-06, P0-11, P0-17, P0-18, P0-19` + `P2`], **`11 / 19` P0 items `FAIL_BLOCKER`** [`P0-03, P0-04, P0-07, P0-08, P0-09, P0-10, P0-12, P0-13, P0-14, P0-15, P0-16`]).
- **Preservation Attestation**: All 11 files in `experiments/R49-QUAL3_aloi_confirm_final_lock/sha256_ledger.json` (`SHA-256: 7509f9f607d08a9404a7a7f79cbd9939deaf5525496e47cc343e4ce8b441387a`), `PREREGISTRATION_R49_ALOI_CONFIRM_v4.md` (`75b282cae2b4905c9862fea2a88b21dd7ab75340ee7880d02533ba6076662059`), prior `R47-QUAL` (`ea048474...`) & `R48-QUAL2` (`652a98c9...`) ledgers, and the complete retained 69-file `T09` archive (`10,219,554,826` bytes) are preserved **100% unmodified** as permanent forensic evidence.
- **Holdout Isolation Status**: **`ALOI-CONFIRM` (`100` physical objects, `7,200` PNGs) remains 100% SEALED (`0` opens, `0 / 1` confirmation attempts consumed; `R49-C1` remains `blocked_pending_r49_qual3_xhigh_go`)**.

---

## 1. Verified Progress & Newly Closed Blockers (`8 / 19` PASS — Doubled from `4 / 19` in `R48-QUAL2`)

1. **Closed cleanly (`PASS`)**: `P0-01` (relative-root canonicalization), `P0-02` (offline HF CPU load + inference under interposer), `P0-05` (3 checkpoint hashes + FP32 check), **`P0-06` (single canonical CPU NumPy `brentq`: `0.0` drift on all 4 auditor counterexamples)**, `P0-11` (direct complementary-mask slopes & boundaries), **`P0-17` (restored historical R28 incremental `g2=(u2-u1)/u1, g3=(u3-u2)/u1, kappa3=1-2*g2+g3` across all 36 rows)**, **`P0-18` (100% exact 64-hex digests across v4 & report)**, **`P0-19` (zero module-level protected-path resolution verified via AST)**, and `P2` (separate supervised vs external replay wall reporting).
2. **Independent raw reconstruction (`T09` archive)**: Independently regenerated bootstrap matrix (`5b8c6692...`) and paired channel traces (`6c707a1a...`), reconstructed `54/54` raw + `15/15` wire files (`10,219,554,826` bytes), `36` incremental rows (`max_err = 9.99e-16`), FA/CP wire-to-score (`2.22e-16`), uncoded/interleaved object utilities (`4.44e-16` / `0`), and verified `assert_tree_equal` caught `750/750` provisional + `5,380/5,380` freeze + `288/288` diagnostic scalar leaf mutations.

---

## 2. Five Headline Blocking Findings Withholding `ALOI-CONFIRM` Unsealing

1. **NEW Scientific Verdict-Reversal Bug in Gate C (`P0-10` / `P0-12`)**: Freeze computed pooled calibration means via `cal.mean(axis=(0, 1))`, whereas `evaluate_track1_gate_c_codec` received `cal.mean(axis=0)` and averaged again, recomputing policies instead of consuming the frozen decisions. Auditor reproduced a full verdict flip on identical codec inputs (`Full−Six = −0.003086 FAIL` under authenticated freeze vs `+0.003086 PASS` under Gate C recomputation, 95% CI `[+0.003086, +0.003086]`).
2. **Evaluation PNG Decoding Still Preceded Calibration Freeze (`P0-10`)**: While eval DINOv2 inference and degraded parity were moved to Phase B, `run_r49_confirm.py:461–493, 573` still opened, decoded, padded, resized, and packed all `2,400` eval PNGs into `eval_x_u8` during S1 before `CAL_POLICY_FREEZE_ATTESTED`.
3. **Exact Rational Tie Boundary Still Broken by Upstream Binary64 (`P0-07`)**: `Fraction(float(dc[0]))` rounds rational inputs before comparison (`[-1, 1/3]` D error `0.118`, `[-1, 1/9]` Full/Six/D/Q errors `0.021–0.156`, `[-1, 1−2^-60]` errors `0.017–0.075`), and a production-type binary64 utility vector (`sum = 0` exactly, `-3.82e-17` in float64) reversed the registered `AAA` tie-break to `AAB`.
4. **24,000-Burst Schedule Verifier Self-Compare & Replay Custody Gap (`P0-09`, `P0-15`, `P0-03/04/08`)**:
   - `verify_all_24000_bursts_wire_schedule` invoked the byte-level schedule serializer on only `5` reference bursts (`723` packets) and self-compared `cams[:, :, :23, 0, :]` against itself.
   - An in-memory contradictory re-ledgered T09 archive (empty `external_open_audit.log` & `mount_receipt.txt`, `FINAL_ADJUDICATION` `rc=11` / `vram_breach=true` / `total_gpu_min=999`, `compute_charge_receipt` `gpu_minutes=-99`, `replayed_scientific_objects` `BOGUS`, failed parity, and 3 duplicate `L2` rows in `confirm_decomp.csv`) passed `replay_r49_confirm.py` with `EXHAUSTIVE_FULL_TREE_REPLAY_PASS: max_err=0.000e+00`.
   - `open_audit_confirm_v3.so` missed `freopen` (unlogged read of unapproved fixture), mount verifier did not authenticate bind source/device/root, and `find_unexpected_nonfinite` exempted non-dependent fields under auxiliary invalid-denom contexts and missed complex NaNs in object arrays.
5. **Authorization, Lifecycle, Shared-GPU & Replay Headroom Gaps (`P0-13`, `P0-14`, `P0-16`)**:
   - Substring verdict parser in `verify_production_authorization` accepted `QUALIFICATION_REPORT.md` itself as independent audit approval, ignored mismatched approved GPU UUID & `NaN` quota, and silently skipped malformed `nvidia-smi` process rows (`[Not Found], 4000` or `--gpu-index 0,1`).
   - One-shot lock was acquired at `S:587–593` BEFORE the global `try..finally` (`S:726`), allowing setup failures (`raw_dir == att_dir`) to consume the lock without finalization/accounting.
   - Independent replay wall time on retained T09 was **`222.314 s`** (vs `84.755 s` submitted under lighter CPU load), leaving only **`37.686 s`** (or **`7.686 s`** after the `30 s` shutdown margin) at `S4 = 1,240 s` inside `1,500 s`.
   - Ledger count mismatch (`20` actual entries vs `18` advertised in v4/report; `448` public NPZ arrays vs `450` advertised).

---

## 3. Binding R49 Stop-Loss Rule Activation (Governance Disposition)

Per the binding stop-loss commitment established in the 12th Advisor Report (`rounds/R48/summary/ADVISOR_REPORT_R45_R48_zh.md`) and `STATUS.md`:
1. **No 4th consecutive pure-infrastructure pre-unseal loop (`R50-QUAL4`) in Round 50**: Three consecutive rounds (`R47–R49`) have exposed diminishing returns from maintaining a ~4,500-line bespoke syscall-interposer/custody harness while deferring substantive scientific discovery.
2. **`ALOI-CONFIRM` stays 100% sealed (`0/1` attempts consumed)**: Zero confirmation claims are made; all existing `COIL-100` (`R43–R44`) and `ALOI-CALIB` (`R46`) findings remain rigorously labeled as calibration/development results.
3. **Immediate Round 50 Substantive Scientific Pivot (80% Main Track / 20% VAR Track)**: Round 50 advances two high-signal, holdout-safe scientific experiments directly answering the Instance C research directive (cross-architecture universality & mechanism dissection of the 3-view higher-order loss law on non-holdout multi-view objects + `VAR-d16` autoregressive conditional-entropy strong short-code soft decoding vs zero-bit `PCA-2opt` MMSE & clean-vs-noisy-prefix readability on non-holdout `COCO2017` dev images). Any future `ALOI-CONFIRM` reactivation will require a radically simplified, audit-first protocol scoped strictly to scientific integrity and real-GPU qualification.
