# Separately Attributed Audit Amendment — `R32-C1`

- **Amendment Date**: `2026-12-29`
- **Superseding Source**: Independent Cross-Model Forensic Audit [R32_audit_C1_C3_codex.md](../../rounds/R32/reviews/R32_audit_C1_C3_codex.md) (`agy-codex --effort xhigh --read-only`)
- **Original Unmodified Supervisor Verdict**: `VALID_QUALIFICATION_COMPLETE` (preserved untouched in immutable `supervisor_receipts.jsonl` and `sha256_ledger.json`)
- **Binding Amended Verdict**: **`INVALID_OR_KILL_STOP`** (Formal preprocessing qualification and resource certification **WITHDRAWN**; numerical measurements preserved strictly as **resource-uncertified engineering diagnostics**!)

## Grounds for Supersession (Original Raw Bytes Preserved Untouched)
1. **P0 — Independent GPU Memory Monitoring Failure**: `external_device_monitor.jsonl` recorded `698` samples (`697` with `gpu_mib = 0.0`, `1` with `gpu_mib = UNKNOWN`, `0` positive external GPU-memory readings — including `0/375` positive samples between model load and S3 completion). Because `supervisor_r32_c1.py` initialized unmatched PID memory to `0.0` rather than `UNKNOWN`, non-matching queries were silently accepted as valid zero-memory readings, violating Section 1.2's independent device monitor requirement and mandating `INVALID_OR_KILL_STOP`. (In-process lifetime allocator peaks were `1.037651 GiB` allocated / `1.599609 GiB` reserved; no VRAM overrun was observed, but independent process-memory certification is unavailable.)
2. **BF16 Cross-Reference Disqualification**: While `HF+BF16 (B)` passed matched-path checks (`64/64` clean `min_cos = 0.996610`, `64/64` M1 matched float `0.999737` / PIL `0.999703`), `R32-AUDIT` showed `1/64` failure on CALIB object `387`, view `20` (row `16`) for omitted cross-reference M1 comparisons (`Af32–Bpil = 0.994791`, `Apil–Bf32 = 0.994546`, `Bf32–Bpil = 0.994458 < 0.995`). Unrestricted BF16 replacement qualification is withheld.
3. **Report Corrections Recorded Here (Without Altering Sealed Receipts)**:
   - Actual monitor count is `698` (`697` `0.0` + `1` `UNKNOWN`), not `800+`.
   - `14 / 15` `A–C` and `A–D` clean failures overlap (clean precision-by-processor interaction `+0.000218 [+0.000105, +0.000373]` is measurably positive; avoid claiming "100% preprocessing").
   - `84.894 s` of `torch` + `transformers` imports were measured in R32; R28's startup cause remains incompletely isolated (avoid exclusive cold-PFS attribution).
   - `1,226.7 s` for `218,400` forwards is a linear **extrapolation** from `7,200` clean `CALIB` images (`S3` ran `7,200` images in `108.087 s`).
   - `S4` internal replay took `0.7797 s`; supervised `S4` step took `2.5206 s`.
   - `Law 22/24A` external transfer remains **`NOT_RUN`**; **`ALOI-CONFIRM` remains 100% SEALED** (`7,382` logged opens = `7,328` CALIB opens across `7,200` distinct CALIB images, `0` blocked, `0` CONFIRM/archive/COIL/holdout).
