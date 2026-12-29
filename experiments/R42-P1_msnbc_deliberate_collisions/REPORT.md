# `R42-P1` Empirical Pilot Report (`R42-REV-B7-v1`): Deliberate Feedback Collisions on `UCI MSNBC.com`

> **Locked Runner Disposition**: **`KILL_FAIL_PREREG_GATES`** under strict joint conjunction (`P1–P6 & P9 PASS`; `P7` **PASS exact `0 W / 0 L` on `P`** but **TRIGGERED `KILL` on `T`** due to a `+158 W / 0 L` (`+1.317 pp`) reliable-feedback residual from non-permutation decoder row omission; `P8` **`KILL_IMPL_NOVELTY`** because unrestricted `T` beats permutation `P` by `+0.217 pp`, `p = 0.0054`).
> **Core Empirical Finding**: On `12,000` untouched real `MSNBC.com` holdout user histories (`0.0` GPU-min, `12.49` CPU-s, `283.2 MiB` peak RSS), **deliberate collision selection (`P`, `T`, and even zero-fit analytical `Ref-XOR`) decisively beat EVERY equal-budget competitor (`B0–B6`, `B8`, `B9`) by `+2.48 pp` to `+2.87 pp` (`p <= 3.67e-21`)**, with **`P` passing ALL 7 structural gates (`P1–P7`) individually (`+4.775 pp`, `573 W / 0 L`, `100%` localized to erased deliberate joint recovery, and exact `0 W / 0 L` on reliable feedback)** while `T` additionally uncovered a secondary non-permutation row-omission channel under reliable feedback (`+158 W / 0 L`). Pending independent forensic audit (`R42-AUDIT`).

---

## 1. Provenance, Pre-Download `G01` Lock & Resource Accounting (`G08` Item 7)

- **Pre-download `G01` local commit**: `736978b20f0cc3e0bbc44a0aceba1c8edb78bb82` (`2026-12-29 15:25:36 +08:00`), locking `PREREGISTRATION.md` (`sha256 = 8bd04c16133e729b...`), `run_r42_p1.py` (`sha256 = 8dc8aba9cbb324f1...`), and `env_lock.txt` BEFORE downloading data.
- **Official archive acquisition**: Downloaded `https://kdd.ics.uci.edu/databases/msnbc/msnbc990928.seq.gz` (`UCI Dataset 133`, DOI `10.24432/C5390X`, CC BY 4.0) at `2026-12-29 15:26:02–15:26:05 +08:00` (`2,352,351` bytes, `sha256 = d0ad0edf726fe265f956b43d2d02bf07b58b5c27df3fdbc7b02b7195061374a2`).
- **Transparent 1-line JSON serialization patch**: Initial execution crashed in `json.dumps(frozen_payload)` (`TypeError: int64 is not JSON serializable`) inside Stage 2 before writing `stage2_val_summary.json` and with zero access to `test_holdout_sealed.csv`. Cast `int(idx)` inside `fb_to_idx` (zero change to splits, optimizers, ties, or predictions; post-fix `sha256` appended to `env_lock.txt`).
- **Single-process, single-thread resource consumption** (`OMP/OPENBLAS/MKL/NUMEXPR/VECLIB_MAXIMUM_THREADS=1`):
  - **GPU**: `0.0` A800 GPU-minutes (ceiling: `0.0`)
  - **Aggregate CPU time**: **`12.4886` CPU-seconds** (wall: `11.4358 s`; ceiling: `600.0` CPU-s -> `2.08%` of budget)
  - **Peak resident memory (`/proc/self/status` `VmHWM`)**: **`283.20 MiB` (`0.2766 GiB`)** (ceiling: `2.0 GiB` -> `13.8%` of cap; Linux `fork()`-inherited `ru_maxrss` separately logged at `8,236.78 MiB`)

---

## 2. Eligibility, Exclusions & Empirical Concentration (`G08` Items 1–3)

- **Header verification (`P1`)**: Parsed all `17` exact category names verbatim (`frontpage, news, tech, local, opinion, on-air, misc, weather, msn-news, health, living, business, msn-sports, sports, summary, bbs, travel`); **zero ID discrepancies** against the published KDD header (`expected == actual` across all 8 editorial groups); verified exactly `989,818` unique user sequences (`row_id 1..989818`).
- **Split scan & coincidence table** (`random.Random(420701)`, verified bit-exact SHA-256 parity `e12fbb736afcd361ff09` between CPython `3.12.8` and `3.10.12`):

| Split | Disjoint Region Size | Scanned Until Quota | Eligible Selected | Excluded (`T < 2`) | Excluded (`< 2` prefix keys) | Eligibility Rate | Unique Exact Seqs | Exact-Seq Coincidence Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train** | `494,909` | `83,248` | `24,000` | `30,706` | `28,542` | `28.83%` | `17,423` | `34.17%` (`8,201/24,000`) |
| **Val** | `247,454` | `41,355` | `12,000` | `15,230` | `14,125` | `29.02%` | `9,277` | `29.30%` (`3,516/12,000`) |
| **Test (Holdout)** | `247,455` | `41,025` | `12,000` | `15,129` | `13,896` | `29.25%` | `9,346` | `28.52%` (`3,422/12,000`) |

- **Empirical concentration & skew-aware analytical ceilings (`M_8, M_16, M_32`)**:
  - Destination distribution is strongly concentrated on `news/local/msn-news` (`24.35%` train / `24.88%` val / `24.43%` test) and `frontpage/summary` (`22.72%` / `22.79%` / `23.14%`), with `opinion/bbs` rarest (`2.98%` / `2.91%` / `2.74%`); destination entropy `2.75–2.76` bits (vs `3.00` uniform); top-1 key pair accounts for `18.2%–18.8%` and top-5 pairs account for `59.4%–59.6%` (`pair_entropy = 3.86–3.88` bits vs `4.81` uniform).
  - **Analytical per-pair genie ceilings** (not directly comparable to single-decoder models without key-pair disclosure):

| Split | `M_8` | `M_16` | `M_32` | 5-bit One-Way Genie Ceiling | Avoidance Genie Ceiling | Unrestricted Interactive Genie Ceiling |
|---|---:|---:|---:|---:|---:|---:|
| **Train (`24,000`)** | `83.50%` | `94.85%` | `98.95%` | `99.475%` | `98.382%` | `98.696%` |
| **Val (`12,000`)** | `83.52%` | `95.11%` | `99.29%` | `99.646%` | `98.473%` | `98.767%` |
| **Test (`12,000`)** | `83.44%` | `94.68%` | `99.18%` | `99.592%` | `98.304%` | `98.665%` |

---

## 3. Pre-Holdout Validation Selection & `P1–P3` Gate Results

- **`P2` (Nondegenerate retrieval)**: **PASS** — every key `0..7` has all `8/8` distinct observed destination values in training (`min_distinct = 8 >= 2`); training mass on `P`'s 1-separating-profile stratum is `14,997 / 24,000` (`62.49% > 0`).
- **`P3` (Pre-holdout validation headroom)**: **PASS** — on `val_split` (`12,000` examples, exact channel-integrated):
  - `p_a = 0.5 * (7,475 / 12,000) = 0.311458`, `e_a (P^-) = 0.343746`, **`p_a * e_a = 0.107063 >> 1/56 = 0.017857`** (`6.0×` required floor!).
  - Validation discordance `P vs B3_sel`: `d = 0.038292` -> exact power at `delta_min = 1/56, N = 12,000` is **`100.00%`**; `P vs B6_sel`: `d = 0.101708` -> exact power is **`99.9985%`** (both `>> 80%`).
- **Frozen validation selection (`B*`)**: Among nonmechanism comparators `B0–B6`, **`B2` (`87.6125%`, `native`) tied identically with `B3` (`87.6125%`, `native`)**, breaking ties by increasing comparator ID to lock **`B* = B2 (native)`** (and `B3` + `B6 (native, 87.4042%)` separately mandated by `P4`).
- **Why `B3` converged identically to `B2` (`g0 == g1`, `(C, U, D) = (13, 0, 15)`)**: Under forced collision avoidance, placing a pair in `U` (`sep0 != sep1`) forbids choosing the colliding profile for joint recovery (`a == b` under `s=0`, or self-transitions `a == i, b == j` under `s=1`). On skewed MSNBC clickstreams, `B3`'s exhaustive 16,384-partition optimizer discovered that sacrificing `g1 != g0` completely (`|U| = 0`, collapsing to a single fixed partition `B2`) outperformed retaining any non-empty forced-separation stratum `U`! By contrast, `P` and `T` both selected two distinct partitions (`g0 = [0,0,1,1,1,1,1,1]`, `g1 = [0,1,0,1,0,1,1,1]`, `(C, U, D) = (7, 15, 6)`), cutting always-colliding pairs from `13` to `7` while exploiting deliberate collisions across the `15` pairs in `U`.

---

## 4. Untouched Holdout Results (`N = 12,000`, `G08` Items 4–6)

### 4.1 Complete Accuracy Table Across All Protocols & Receiver Variants (`Val` vs `Holdout`)

| Protocol | Feedback `(C, U, D)` | Val (`native`) | Val (`B8`) | Val (`B9`) | Selected Receiver | **Holdout (`native`)** | **Holdout (`B8`)** | **Holdout (`B9`)** |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **`B0`** (Receiver-only mode) | — | `30.267%` | `30.267%` | `30.267%` | `native` | `30.750%` | `30.750%` | `30.750%` |
| **`B1`** (Direct-value + opt FB) | `(7, 15, 6)` | `85.981%` | `85.992%` | `85.981%` | `B8` | `86.117%` | `86.067%` | `86.117%` |
| **`B2`** (Fixed single FB = `B*`) | `(13, 0, 15)` | `87.613%` | `87.613%` | `85.950%` | `native` | **`88.008%`** | `88.008%` | `86.392%` |
| **`B3`** (Opt. collision avoidance) | `(13, 0, 15)` | `87.613%` | `87.613%` | `85.950%` | `native` | **`88.008%`** | `88.008%` | `86.392%` |
| **`B4`** (Fixed XOR avoidance) | `(4, 16, 8)` | `84.198%` | `84.971%` | `81.427%` | `B8` | `84.042%` | `84.783%` | `81.525%` |
| **`B5`** (4-bit forward VQ, 16 rows) | — | `81.767%` | `81.767%` | `79.825%` | `native` | `82.358%` | `82.358%` | `80.292%` |
| **`B6`** (5-bit forward VQ, 32 rows) | — | `87.404%` | `87.404%` | `82.354%` | `native` | **`87.833%`** | `87.833%` | `82.400%` |
| **`Ref-XOR`** (Zero-fit analytical) | `(4, 16, 8)` | `88.617%` | `88.952%` | `86.283%` | `B8` | **`88.775%`** | `89.100%` | `86.508%` |
| **`P`** (Permutation-row opt.) | `(7, 15, 6)` | `90.096%` | `90.133%` | `87.458%` | `B8` | **`90.483%`** | `90.508%` | `87.808%` |
| **`T` (`B7`)** (Unrestricted table) | `(7, 15, 6)` | `90.260%` | `90.260%` | `87.650%` | `native` | **`90.700%`** | `90.700%` | `88.075%` |

### 4.2 Primary Holdout Paired Comparisons (`P4` & `P8`, `N = 12,000`, `delta_min = 1/56 = 1.7857 pp`)

| Comparison | `Acc(A)` | `Acc(B)` | Diff (`pp`) | Net Wins (`W - L`) | `W` | `L` | Discordant (`%`) | Exact Two-Sided `p` | Meets `>= 1/56`? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`P` vs `B*` / `B3` (`B2`/`B3` native)** | `90.483%` | `88.008%` | **`+2.475 pp`** | **`+297`** | `379` | `82` | `461` (`3.84%`) | `1.11 × 10⁻⁴⁶` | **PASS** |
| **`P` vs `B6` (5-bit forward VQ)** | `90.483%` | `87.833%` | **`+2.650 pp`** | **`+318`** | `730` | `412` | `1,142` (`9.52%`) | `3.67 × 10⁻²¹` | **PASS** |
| **`T` vs `B*` / `B3` (`B2`/`B3` native)** | `90.700%` | `88.008%` | **`+2.692 pp`** | **`+323`** | `379` | `56` | `435` (`3.63%`) | `5.22 × 10⁻⁶⁰` | **PASS** |
| **`T` vs `B6` (5-bit forward VQ)** | `90.700%` | `87.833%` | **`+2.867 pp`** | **`+344`** | `738` | `394` | `1,132` (`9.43%`) | `9.18 × 10⁻²⁵` | **PASS** |
| **`P8`: `P (native)` vs `T (native)`** | `90.483%` | `90.700%` | **`-0.217 pp`** | `-26` | `28` | `54` | `82` (`0.68%`) | `5.44 × 10⁻³` | **KILL (`T > P`)** |
| **`P8`: `P (native)` vs `P (B8)`** | `90.483%` | `90.508%` | `-0.025 pp` | `-3` | `2` | `5` | `7` (`0.06%`) | `0.4531` | Tie |
| **`P8`: `P (native)` vs `P (B9)`** | `90.483%` | `87.808%` | `+2.675 pp` | `+321` | `335` | `14` | `349` (`2.91%`) | `6.37 × 10⁻⁸¹` | `P > B9` |

### 4.3 Forced-Separation Mechanism Intervention (`P5`, `P6`) & Reliable-Feedback Negative Control (`P7`)

| Policy | Overall `A vs A^-` (`W / L`, `pp`, `p`) | Profile Changes (`delib_JR`) | Erased Delib. JR (`W / L`, `p`) | Erased Non-JR (`W / L`) | Delivered FB (`W / L`) | **`P7` Reliable FB (`erased=0`)** |
|---|---|---:|---:|---:|---:|---|
| **`Ref-XOR`** | `88.775%` vs `84.042%` (**`568 / 0`**, `+4.733 pp`, `2.07e-171`) | `2,236` (`2,236`) | **`568 / 0`** (`2.07e-171`) | `0 / 0` | `0 / 0` | `96.392%` vs `96.392%` (**`0 / 0`**, exact `0.0`) |
| **`P`** | `90.483%` vs `85.708%` (**`573 / 0`**, `+4.775 pp`, `6.47e-173`) | `2,322` (`2,322`) | **`573 / 0`** (`6.47e-173`) | `0 / 0` | `0 / 0` | `99.375%` vs `99.375%` (**`0 / 0`**, exact `0.0`) |
| **`T`** | `90.700%` vs `85.192%` (**`661 / 0`**, `+5.508 pp`, `2.09e-199`) | `2,353` (`2,353`) | **`580 / 0`** (`5.05e-175`) | `0 / 0` | **`81 / 0`** | `99.267%` vs `97.950%` (**`158 / 0`**, `+1.317 pp`, `5.47e-48`) |

- **Root Cause of `T`'s `P7` Reliable-Feedback Residual (`158 W / 0 L`)**: Inspection of `frozen_models.json` reveals that because `T` permits non-permutation decoder rows, `T` dropped the rare/self value `q` from `D_T[s=1, q]` for `q in {3, 4, 5, 6}` (and dropped `3` from `D_T[s=1, 7]`) to duplicate high-frequency destinations (`1, 4`) and create extra joint-recovery collisions under `s=1`. On sources where `s=0` collides (but contains all 8 values) and `s=1` separates (but omits `v = q`), forcing `T^-` onto `s=1` incurs losses EVEN when feedback arrives reliably (`81 W / 0 L` in main test; `158 W / 0 L` in `P7`). Thus `T`'s `+5.508 pp` intervention gain is a sum of **`+4.833 pp` (`580 W / 0 L`, `p = 5.05e-175`) from erased deliberate joint recovery** PLUS **`+0.675 pp` (`81 W / 0 L`) from non-permutation decoder-row omission asymmetry**. By contrast, `P` (bijective rows) and `Ref-XOR` exhibit **zero** decoder-row omission and **exact `0 W / 0 L`** under `P7`.

---

## 5. Individual `P1–P9` Gate Verdicts (`G08` Item 8)

| Gate | Verdict | Exact Empirical Basis |
|---|---|---|
| **P1** Data integrity | **PASS** | Official archive (`d0ad0edf...`), exact 17 header names (`0` discrepancies), `989,818` unique rows, `24k/12k/12k` disjoint splits. |
| **P2** Nondegenerate retrieval | **PASS** | `8/8` distinct destinations per key in train; `14,997/24,000` train mass in `P`'s 1-separating-profile stratum. |
| **P3** Pre-holdout validation headroom | **PASS** | `p_a * e_a = 0.107063 >= 1/56`; exact validation power `100.00%` (`B3`) and `99.9985%` (`B6`) `>= 80%`. |
| **P4** Competitive superiority | **PASS** | Both `P` (`+2.475 / +2.650 pp`) and `T` (`+2.692 / +2.867 pp`) beat `B*`/`B3` and `B6` by `> 1/56` (`p <= 3.67e-21`). |
| **P5** Structural necessity | **PASS** | `P vs P^-`: `573 / 0` (`+4.775 pp`, `6.47e-173`); `T vs T^-`: `661 / 0` (`+5.508 pp`, `2.09e-199`). |
| **P6** Mechanism localization | **PASS** | `P`: `573/573` wins on erased deliberate JR, `0` non-JR wins, `0/0` delivered FB; `T`: `580/0` (`5.05e-175`) on erased deliberate JR. |
| **P7** Reliable-feedback negative control | **KILL (on `T`; PASS exact `0/0` on `P`)** | `P` & `Ref-XOR` show exact `0 W / 0 L` (`diff = 0.0`); `T` shows `+158 W / 0 L` (`+1.317 pp`, `5.47e-48`) from non-permutation row omission, triggering the locked `p7_T_no_other` kill check. |
| **P8** Implementation novelty | **KILL (`KILL_IMPL_NOVELTY`)** | Unrestricted lookup `T` (`90.700%`) beats `P` (`90.483%`) by `+0.217 pp` (`54 vs 28`, `p = 0.0054`), ruling out specialized permutation-encoder superiority. |
| **P9** Reproducibility & budget | **PASS** | Frozen tables (`frozen_models.json`), per-unit CSV (`per_unit_holdout.csv`), `0.0` GPU-min, `12.49 CPU-s <= 600s`, `283.2 MiB <= 2 GiB`. |

- **Locked Disposition**: `KILL_FAIL_PREREG_GATES` (strict joint conjunction blocked on `T`'s `P7` secondary row-omission residual; `P` independently clears `P1–P7` cleanly, and `P8` restricts any surviving claim strictly to the structural mechanism rather than specialized encoder novelty). Awaiting independent forensic audit (`R42-AUDIT`) for final disposition and wording confirmation.

---

## 6. Reproducibility Artifacts (Relative Paths)
- Pre-registration lock: [PREREGISTRATION.md](PREREGISTRATION.md) ｜ [env_lock.txt](env_lock.txt) ｜ [download_receipt.json](download_receipt.json)
- Locked single-thread runner: [run_r42_p1.py](run_r42_p1.py)
- Raw & summary receipts: [stage1_ingest_receipt.json](stage1_ingest_receipt.json) ｜ [stage2_val_summary.json](stage2_val_summary.json) ｜ [frozen_models.json](frozen_models.json) ｜ [per_unit_holdout.csv](per_unit_holdout.csv) ｜ [final_results.json](final_results.json)
