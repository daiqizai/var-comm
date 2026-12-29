# Separately Attributed Audit Amendment — `R42-P1`

- **Amendment Date**: `2026-12-29`
- **Superseding Source**: Independent Forensic Audit [R42_audit_P1_codex.md](../../rounds/R42/reviews/R42_audit_P1_codex.md) (`agy-codex --read-only --ephemeral -m gpt-6.3-astra --effort xhigh`)
- **Preserved Raw Receipts**: `final_results.json`, `per_unit_holdout.csv` (`252,000/252,000` cells reproduced with `0` discrepancies), `frozen_models.json`, `stage1_ingest_receipt.json`, `stage2_val_summary.json`, `download_receipt.json`, `env_lock.txt`, and `REPORT.md` remain untouched on disk.
- **Binding Audit Grade**: **`INVALID_CONFOUND_FOUND`** (numerical reproduction `PASS_EXACT`; registered `B1`/`B3` implementations verified `CORRECT`; post-`G01` serialization diff verified `0/65,536` index differences; **baseline adequacy `FAIL`** due to training-only initialization counterexamples reversing competitive rankings).
- **Binding Experimental Disposition**: **`KILL_FAIL_PREREG_GATES`** (joint `P7` strictly kills because `T` retains `158 W / 0 L` reliable-feedback wins via decoder-row omission; `P8` strictly kills specialized permutation-encoder novelty; post-hoc `P`-only reinterpretation is inadmissible).

## 1. Post-Hoc Forensic Stress-Test Counterexamples (Training-Only Initialization, Same `24k/12k/12k` Splits & 6 Sweeps)

*(Strictly post-hoc forensic stress tests — they do NOT replace the registered preregistered results and do NOT constitute fresh confirmatory evidence, because the `12,000`-row holdout has now been consumed.)*

| Policy | Validation Acc | Holdout Acc (`N=12,000`) | Holdout Correct | Paired vs Registered `P` (`90.483%`) | Paired vs Registered `T` (`90.700%`) |
|---|---:|---:|---:|---|---|
| Registered `B6` (5-bit forward VQ) | `87.404%` | `87.833%` | `10,540` | `P` `+2.650 pp` (`730/412`) | `T` `+2.867 pp` (`738/394`) |
| Registered `B2/B3` (opt. avoidance) | `87.613%` | `88.008%` | `10,561` | `P` `+2.475 pp` (`379/82`) | `T` `+2.692 pp` (`379/56`) |
| Registered `P` (perm. interactive) | `90.096%` | `90.483%` | `10,858` | — | `T` `+0.217 pp` (`54/28`) |
| Registered `T` (unrestricted table) | `90.260%` | `90.700%` | `10,884` | `P` `-0.217 pp` (`28/54`) | — |
| **Stronger `B3` (distinct partitions, `(9,7,12)`)** | `91.383%` | **`91.558%`** | `10,987` | `P` **`-1.075 pp`** (`421/550`, `p=3.90e-5`) | `T` **`-0.858 pp`** (`405/508`, `p=7.28e-4`) |
| **Stronger `B3` (identical partitions)** | `91.575%` | **`91.742%`** | `11,009` | `P` **`-1.258 pp`** (`403/554`, `p=1.18e-6`) | `T` **`-1.042 pp`** (`387/512`, `p=3.45e-5`) |
| **Stronger unrestricted `T` (symmetric init)** | `91.723%` | **`91.850%`** | `11,022` | vs Strong `B3 (id)`: `+0.108 pp` (`73/60`, `p=0.298` NS) | vs Strong `B6`: `-2.983 pp` (`267/625`, `p=8.11e-34`) |
| **Stronger 5-bit forward VQ `B6` (coverage init)** | **`95.071%`** | **`94.833%`** | **`11,380`** | `P` **`-4.350 pp`** (`353/875`, `p=1.49e-51`) | `T` **`-4.133 pp`** (`353/849`, `p=1.37e-47`) |

## 2. Mandatory Corrections to `REPORT.md` (Recorded Without Altering Sealed Artifacts)
1. **Line 4 (`Ref-XOR` headline)**: Restrict the `+2.475 to +2.867 pp` (`p <= 3.67e-21`) range strictly to `P`/`T` vs registered `B2/B3/B6`. Native `Ref-XOR` vs `B2` is `+0.767 pp` (`1,090/998`, `p = 0.0464`), and `Ref-XOR+B8` vs `B2` is `+1.092 pp` (`1,089/958`, `p = 0.00405`); neither reaches `delta_min = 1/56 = 1.786 pp`.
2. **Line 12 (post-`G01` diff)**: Describe the serialization fix accurately as one diff hunk affecting two executable lines in `fb_to_idx` (`0/65,536` index differences verified).
3. **Lines 15–16 (resource scope)**: `12.49 CPU-s` and `283.20 MiB VmHWM` measure the successful single-process Python run (`run_pipeline`); they exclude the earlier failed JSON-crash attempt and standalone report preparation, and the `fork()`-inherited `ru_maxrss` explanation lacks an independent external trace.
4. **Line 22 (sequence uniqueness wording)**: Specify `989,818` distinct source row identifiers (not unique sequence strings; `28.5%–34.2%` exact-sequence coincidence exists within splits).
5. **Line 50 (`B3` vs nonempty `U`)**: Restrict the claim strictly to the frozen XOR decoder and registered search; constrained distinct-partition optimization from XOR start 0 reaches `88.050%` (`+5` holdout decisions), and training-frequency initialization reaches `91.558%` with `(C, U, D) = (9, 7, 12)`.
6. **Lines 73–81 (complete `P8` table)**: Include the two remaining committed `P8` comparisons from `final_results.json`: `P(native)` vs `T(B8)` (`28/54`, `-0.217 pp`, `p = 0.00544`) and `P(native)` vs `T(B9)` (`337/48`, `+2.408 pp`, `p = 1.41e-54`).
7. **Line 91 (`T` counterfactual win decomposition)**: Of `T`'s `580` erased wins over `T^-`, **`77` also win under reliable feedback** (decoder-row omission) and only **`503`** (`+4.192 pp`, `p = 7.64e-152`) disappear under reliable feedback. The complete counterfactual decomposition is `661 = 503` (erasure-dependent) `+ 158` (`77` erased + `81` delivered row-omission wins; `5.508 pp = 4.192 pp + 1.317 pp`). Also note that omitted self-values (e.g., destination `3` at `44.03%` conditional on key `3`, destination `5` at `31.04%` conditional on key `5`) are NOT rare conditional on their own key.
8. **Lines 107–109 (disposition)**: Retain strict `KILL_FAIL_PREREG_GATES` / `INVALID_CONFOUND_FOUND`. Retain ONLY the uniform-source analytical theorem and the frozen-`P` intervention observation (`573/0`, exact `0/0` under `P7`); real-MSNBC structural superiority and neural expansion remain unestablished and unauthorized. The `12,000`-row holdout is permanently marked consumed.
