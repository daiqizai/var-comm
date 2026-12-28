# Round 24 · Slot #2 (`R24-C2`) Pilot Report

**Final Verdict:** `KILL_STOP-SCIENTIFIC (S3_INSUFFICIENT_MARGIN, GREEDY_DOMINATED)`  
**S4/S5 Execution Mode:** `POST_KILL_DIAGNOSTIC_ONLY`  
**Holdouts Opened:** `0/18` (strictly untouched)  
**Compute Used:** `169.26` wall-s / `169.11` single-thread CPU-s (`2.82` CPU-min <= 15.0 cap), `0.0` GPU-s

## 1. Dataset Integrity, Empirical Eligibility Adjustment & Map Hygiene (`S1`)

- **Archive SHA-256:** `f3059ab31472bcb2e34020602fb2d3df4b8552904b1dbadf18e819919aef19e7` (exact match verified).
- **Selected Families (8 distinct, alphabetical scan, 8/8 unique `64³` crop SHA-256):** `A1, BA1, BB1, BC1, C1, Complex, DA1, DB1`.
- **Transparent Empirical Adjustment:** Pre-flight inspection showed real thin-walled Warframe 3D architectural crops have occupied fractions in `[0.055, 0.153]` (`free_fraction ∈ [0.847, 0.945]`, zero crops with `occ >= 0.20`), yet conservative `4³` coarse blocking yields `632–1,170` mixed blocks and drops `r = 1.0` coarse pair retention to `0.778–0.871` (`< 0.90`). Only the `free_fraction` upper bound was adjusted from `[0.20, 0.80]` to `[0.20, 0.95]` (`occ ∈ [0.05, 0.80]`). Under this exact deterministic selector-blind rule, `Complex` (`occ=0.0555`, `mixed=632`, `ret1=0.801`) qualified as the 6th family alongside `A1, BA1, BB1, BC1, C1, DA1, DB1`; `DC1..Simple` remain untouched.

| Map | Family | Origin `(x,y,z)` | `occ` | Mixed Blks | `LCC (r=1/2/3)` | `D_0` Pair Ret `(r=1/2/3)` | Budgets `B_low/B_mid/B_high` (B) |
|---:|---|---|---:|---:|---|---|---|
| 0 | `A1` | `(690,242,114)` | 0.0671 | 754 | 242043/223697/206497 | 0.778/0.739/0.671 | 826/1357/2147 |
| 1 | `BA1` | `(242,370,434)` | 0.0590 | 743 | 231072/219209/208805 | 0.842/0.831/0.803 | 721/1214/1929 |
| 2 | `BB1` | `(306,242,178)` | 0.0703 | 645 | 236622/226315/218525 | 0.871/0.869/0.844 | 803/1240/1844 |
| 3 | `BC1` | `(306,114,114)` | 0.0794 | 897 | 226034/211155/198775 | 0.805/0.802/0.777 | 829/1391/2172 |
| 4 | `C1` | `(242,370,370)` | 0.0943 | 1170 | 160887/152231/144497 | 0.806/0.821/0.819 | 807/1273/2157 |
| 5 | `Complex` | `(114,50,50)` | 0.0555 | 632 | 246929/229624/216479 | 0.801/0.800/0.763 | 763/1221/1876 |
| 6 | `DA1` | `(114,114,306)` | 0.0580 | 639 | 243132/228976/216294 | 0.823/0.786/0.720 | 794/1234/1915 |
| 7 | `DB1` | `(114,114,242)` | 0.1161 | 1106 | 214783/198698/186512 | 0.784/0.775/0.732 | 899/1664/2895 |

## 2. Mandatory Implementation & Exactness Audits (`S1–S3`)

- **S1 Exact Local-Halo `H_greedy` 20-Probe Check (Map 0, `D_0` + `D_10`):** `max_abs_diff = 0` -> **PASS**.
- **S2 Raster-Order X-Flip Invariance (`H1` on Map 0):** `max_abs_diff = 0.000e+00` -> **PASS**.
- **S2 Exact Wire-Format Packing & Zero False-Free Audit:** `120/120` bitstreams `<= B_target`, `0` budget violations, `0` false-free voxels -> **PASS**.
- **S3 Global Zero-Collision Path Replay Audit:** `59789` 6-connected A* paths replayed on true `EDT >= r`, `0` collisions (`0.0%`) -> **PASS**.

## 3. Executable 6-Connected A* Navigation Results (`S3–S4`)

Unrefined conservative `D_0` reference navigation success (`r_avg`): **Uniform = `79.12%`** (`r1=82.00%, r2=80.75%, r3=74.62%`), **Octant-balanced = `73.38%`**.

### 3.1 Aggregate Performance, Byte Parity & Occupancy IoU/F1 Across Budgets (`8 maps × 3 radii`)

| Budget | Selector | Mean Blks | Mean Bytes | Uniform Nav% | Uniform Conn% | Octant Nav% | Octant Conn% | Occ IoU | Free IoU | Mean Enc CPU (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B_low` | `H0` | 59.4 | 803.6 | 81.79% | 82.17% | 77.04% | 77.58% | 0.4018 | 0.8778 | 0.0020 |
| `B_low` | `H2b` | 57.9 | 804.2 | 82.00% | 82.46% | 77.71% | 78.25% | 0.4006 | 0.8773 | 0.0342 |
| `B_low` | `H2a` | 34.0 | 801.1 | 79.29% | 79.67% | 73.67% | 74.42% | 0.3848 | 0.8692 | 1.3346 |
| `B_low` | `H1` | 36.9 | 801.1 | 79.67% | 80.00% | 74.42% | 75.04% | 0.3858 | 0.8698 | 1.3442 |
| `B_low` | `H_greedy` | 49.9 | 803.8 | 82.62% | 83.00% | 77.58% | 78.12% | 0.3952 | 0.8746 | 1.0207 |
| `B_mid` | `H0` | 167.8 | 1321.1 | 86.08% | 86.38% | 83.33% | 83.79% | 0.4634 | 0.9041 | 0.0020 |
| `B_mid` | `H2b` | 163.8 | 1321.4 | 86.46% | 86.83% | 83.12% | 83.75% | 0.4597 | 0.9027 | 0.0342 |
| `B_mid` | `H2a` | 108.0 | 1322.2 | 79.88% | 80.21% | 74.79% | 75.33% | 0.4094 | 0.8816 | 1.3346 |
| `B_mid` | `H1` | 114.8 | 1321.5 | 81.17% | 81.50% | 75.62% | 76.21% | 0.4129 | 0.8834 | 1.3442 |
| `B_mid` | `H_greedy` | 153.2 | 1320.9 | 88.92% | 89.21% | 85.08% | 85.58% | 0.4464 | 0.8978 | 2.2187 |
| `B_high` | `H0` | 308.2 | 2114.6 | 91.79% | 91.92% | 88.67% | 89.04% | 0.5559 | 0.9340 | 0.0020 |
| `B_high` | `H2b` | 304.1 | 2114.4 | 92.08% | 92.21% | 89.33% | 89.71% | 0.5497 | 0.9322 | 0.0342 |
| `B_high` | `H2a` | 225.5 | 2111.0 | 81.79% | 82.00% | 76.58% | 76.88% | 0.4527 | 0.9004 | 1.3346 |
| `B_high` | `H1` | 230.8 | 2112.5 | 83.42% | 83.54% | 78.54% | 78.71% | 0.4593 | 0.9028 | 1.3442 |
| `B_high` | `H_greedy` | 285.5 | 2112.6 | 94.83% | 95.04% | 92.21% | 92.67% | 0.5232 | 0.9242 | 3.6156 |

### 3.2 Paired Contrasts with 1,000-Resample Map-Clustered Bootstrap 95% CIs (`r_avg`, pp)

| Budget | Mode | Contrast | Mean A% | Mean B% | Diff (pp) | 95% CI (pp) | Min/Max Map (pp) | W/T/L |
|---|---|---|---:|---:|---:|---:|---|---|
| `B_low` | `uniform` | `H1 - H0` | 79.67% | 81.79% | -2.13 | [-2.88, -1.25] | -3.67 / +0.33 | 1/0/7 |
| `B_low` | `uniform` | `H1 - H2b` | 79.67% | 82.00% | -2.33 | [-3.33, -1.21] | -4.67 / +0.67 | 1/0/7 |
| `B_low` | `uniform` | `H1 - H2a` | 79.67% | 79.29% | +0.37 | [+0.08, +0.71] | +0.00 / +1.33 | 4/4/0 |
| `B_low` | `uniform` | `H_greedy - H1` | 82.62% | 79.67% | +2.96 | [+2.08, +3.71] | +0.33 / +4.67 | 8/0/0 |
| `B_low` | `uniform` | `H_greedy - H0` | 82.62% | 81.79% | +0.83 | [+0.29, +1.46] | -0.33 / +2.33 | 7/0/1 |
| `B_low` | `octant_balanced` | `H1 - H0` | 74.42% | 77.04% | -2.62 | [-3.79, -1.54] | -5.00 / -0.67 | 0/0/8 |
| `B_low` | `octant_balanced` | `H1 - H2b` | 74.42% | 77.71% | -3.29 | [-4.46, -2.17] | -6.00 / -1.00 | 0/0/8 |
| `B_low` | `octant_balanced` | `H1 - H2a` | 74.42% | 73.67% | +0.75 | [+0.33, +1.33] | +0.00 / +2.67 | 7/1/0 |
| `B_low` | `octant_balanced` | `H_greedy - H1` | 77.58% | 74.42% | +3.17 | [+2.25, +4.25] | +1.67 / +5.67 | 8/0/0 |
| `B_low` | `octant_balanced` | `H_greedy - H0` | 77.58% | 77.04% | +0.54 | [-0.42, +1.71] | -1.00 / +4.00 | 4/1/3 |
| `B_mid` | `uniform` | `H1 - H0` | 81.17% | 86.08% | -4.92 | [-6.29, -3.67] | -7.67 / -2.00 | 0/0/8 |
| `B_mid` | `uniform` | `H1 - H2b` | 81.17% | 86.46% | -5.29 | [-6.83, -3.83] | -8.67 / -2.33 | 0/0/8 |
| `B_mid` | `uniform` | `H1 - H2a` | 81.17% | 79.88% | +1.29 | [+0.54, +2.00] | +0.00 / +2.67 | 5/3/0 |
| `B_mid` | `uniform` | `H_greedy - H1` | 88.92% | 81.17% | +7.75 | [+5.54, +10.33] | +3.33 / +14.67 | 8/0/0 |
| `B_mid` | `uniform` | `H_greedy - H0` | 88.92% | 86.08% | +2.83 | [+1.37, +5.29] | +1.00 / +11.00 | 8/0/0 |
| `B_mid` | `octant_balanced` | `H1 - H0` | 75.62% | 83.33% | -7.71 | [-10.13, -5.58] | -14.33 / -3.67 | 0/0/8 |
| `B_mid` | `octant_balanced` | `H1 - H2b` | 75.62% | 83.12% | -7.50 | [-10.08, -5.21] | -14.33 / -2.67 | 0/0/8 |
| `B_mid` | `octant_balanced` | `H1 - H2a` | 75.62% | 74.79% | +0.83 | [+0.33, +1.33] | -0.33 / +2.00 | 6/1/1 |
| `B_mid` | `octant_balanced` | `H_greedy - H1` | 85.08% | 75.62% | +9.46 | [+6.00, +13.13] | +3.33 / +19.67 | 8/0/0 |
| `B_mid` | `octant_balanced` | `H_greedy - H0` | 85.08% | 83.33% | +1.75 | [-0.13, +4.63] | -1.00 / +11.33 | 5/1/2 |
| `B_high` | `uniform` | `H1 - H0` | 83.42% | 91.79% | -8.38 | [-10.50, -6.46] | -14.00 / -5.00 | 0/0/8 |
| `B_high` | `uniform` | `H1 - H2b` | 83.42% | 92.08% | -8.67 | [-10.92, -6.87] | -16.00 / -6.33 | 0/0/8 |
| `B_high` | `uniform` | `H1 - H2a` | 83.42% | 81.79% | +1.62 | [+0.37, +3.25] | +0.00 / +6.00 | 4/4/0 |
| `B_high` | `uniform` | `H_greedy - H1` | 94.83% | 83.42% | +11.42 | [+8.67, +14.71] | +7.67 / +20.33 | 8/0/0 |
| `B_high` | `uniform` | `H_greedy - H0` | 94.83% | 91.79% | +3.04 | [+0.75, +6.79] | -1.00 / +15.33 | 7/0/1 |
| `B_high` | `octant_balanced` | `H1 - H0` | 78.54% | 88.67% | -10.13 | [-13.58, -7.04] | -20.00 / -5.00 | 0/0/8 |
| `B_high` | `octant_balanced` | `H1 - H2b` | 78.54% | 89.33% | -10.79 | [-14.21, -7.46] | -19.67 / -4.67 | 0/0/8 |
| `B_high` | `octant_balanced` | `H1 - H2a` | 78.54% | 76.58% | +1.96 | [+0.21, +4.34] | -0.33 / +9.33 | 5/2/1 |
| `B_high` | `octant_balanced` | `H_greedy - H1` | 92.21% | 78.54% | +13.67 | [+9.08, +19.12] | +6.00 / +27.67 | 8/0/0 |
| `B_high` | `octant_balanced` | `H_greedy - H0` | 92.21% | 88.67% | +3.54 | [+1.46, +6.63] | +0.00 / +13.67 | 7/1/0 |

### 3.3 Radius Breakdown at `B_mid` (Uniform / Octant-Balanced Nav%)

| Radius | `H0` | `H2b` | `H2a` | `H1` | `H_greedy` |
|---|---:|---:|---:|---:|---:|
| `r = 1.0` | 89.12% / 86.62% | 89.12% / 86.88% | 83.12% / 80.38% | 84.50% / 81.12% | 90.75% / 87.25% |
| `r = 2.0` | 87.88% / 83.87% | 88.12% / 83.75% | 81.75% / 75.38% | 82.75% / 76.12% | 89.12% / 85.00% |
| `r = 3.0` | 81.25% / 79.50% | 82.12% / 78.75% | 74.75% / 68.62% | 76.25% / 69.62% | 86.88% / 83.00% |

### 3.4 Per-Map Breakdown at `B_mid` (`r_avg`, Uniform Nav%)

| Map | Family | `H0` | `H2b` | `H2a` | `H1` | `H_greedy` | `H1 - H0` | `H1 - H2a` | `H_greedy - H1` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `A1` | 81.33% | 81.67% | 75.33% | 77.67% | 82.33% | -3.67 | +2.33 | +4.67 |
| 1 | `BA1` | 91.00% | 91.67% | 82.33% | 83.33% | 94.00% | -7.67 | +1.00 | +10.67 |
| 2 | `BB1` | 91.33% | 91.67% | 82.67% | 85.33% | 92.33% | -6.00 | +2.67 | +7.00 |
| 3 | `BC1` | 86.00% | 86.00% | 80.33% | 82.33% | 87.67% | -3.67 | +2.00 | +5.33 |
| 4 | `C1` | 80.33% | 80.00% | 76.67% | 76.67% | 91.33% | -3.67 | +0.00 | +14.67 |
| 5 | `Complex` | 86.00% | 86.67% | 81.00% | 81.00% | 87.67% | -5.00 | +0.00 | +6.67 |
| 6 | `DA1` | 86.67% | 87.00% | 82.33% | 84.67% | 88.00% | -2.00 | +2.33 | +3.33 |
| 7 | `DB1` | 86.00% | 87.00% | 78.33% | 78.33% | 88.00% | -7.67 | +0.00 | +9.67 |

## 4. Diagnostics: Pareto Frontier, IoU Inversion & Supermodularity (`S4`)

- **Encoder CPU Pareto Ratio:** Mean `CPU(H1) = 1.3442 s/map`, `CPU(H_greedy@B_mid) = 2.2187 s/map` (ratio = **`1.65x`**), `CPU(H_greedy@B_high) = 3.6156 s/map` (ratio = **`2.69x`**).
- **Occupancy IoU/F1 Inversion (`B_mid`):** Observed (3 pairs): `H_greedy` beats `H0` by `+2.83 pp` despite `-0.0169` lower Occ IoU; `H_greedy` beats `H2b` by `+2.46 pp` despite `-0.0132` lower Occ IoU; `H2b` beats `H0` by `+0.38 pp` despite `-0.0037` lower Occ IoU.
- **Multi-Block Corridor Supermodularity (`H1@B_mid` blocks with zero 1-step `D_0` gain yet supporting `B_mid` paths):**
  - `r = 1.0`: `1/918` (`0.1%`) had `DeltaPairs_r(b|D_0) == 0`; `0` (`0.0%` of selected) supported executed `B_mid` paths (`0` on paths unsolved in `D_0`).
  - `r = 2.0`: `305/918` (`33.2%`) had `DeltaPairs_r(b|D_0) == 0`; `8` (`0.9%` of selected) supported executed `B_mid` paths (`0` on paths unsolved in `D_0`).
  - `r = 3.0`: `685/918` (`74.6%`) had `DeltaPairs_r(b|D_0) == 0`; `42` (`4.6%` of selected) supported executed `B_mid` paths (`30` on paths unsolved in `D_0`).
  - Combined across all 3 radii (`sum DeltaPairs(b|D_0) == 0`): `1/918` blocks (`0` used on paths).

## 5. Scientific Gate Scorecard & Verdict

1. **S3 Margin Gate (`H1 - H0 >= +5.0 pp` AND `H1 - H2a >= +5.0 pp` on `B_mid` uniform `r_avg`):** `H1 - H0 = -4.92 pp`, `H1 - H2a = +1.29 pp` -> **FAIL (S3_INSUFFICIENT_MARGIN)**.
2. **S4 Lethal Greedy Gate (`H_greedy - H1` on `B_mid` uniform `r_avg`):** `H_greedy - H1 = +7.75 pp` at `CPU_ratio = 1.65x` -> **FAIL (GREEDY_DOMINATED)**.
3. **S4 Region-Balanced Gate (`H1 - H2a >= 0.0 pp` on `B_mid` octant-balanced `r_avg`):** `H1 - H2a = +0.83 pp` -> **PASS**.

**Final Sealed Verdict:** `KILL_STOP-SCIENTIFIC (S3_INSUFFICIENT_MARGIN, GREEDY_DOMINATED)`

## 6. Scientific Failure-Mode & Worst-Map Diagnosis

1. **Dual Failure of `EDT_true` Pore-Throat Percolation (`H1`) — Not Merely an Entropy Tax:**
   - *Exact-byte `zlib` compressibility tax:* At `B_mid` (`~1,321 B` mean across all selectors), `H0` (`167.8` blocks), `H2b` (`163.8` blocks), and `H_greedy` (`153.2` blocks) pack `33–46%` more blocks than `H1` (`114.8` blocks) and `H2a` (`108.0` blocks) because `H1/H2a` prioritize intricate architectural saddle/crevice blocks whose high-entropy 64-bit bitmaps and scattered `block_id`s compress worse (`~6.9 B/block` vs `~4.7 B/block`).
   - *Block-count-independent `D_0`-blindness:* Crucially, `H1` still loses even with **more blocks and more bytes**: `H1@B_high` (`230.8` blocks, `2,112.5 B`, `83.42%` uniform nav) trails `H0@B_mid` (`167.8` blocks, `1,321.1 B`, `86.08%`) by `-2.66 pp` and `H_greedy@B_mid` (`153.2` blocks, `1,320.9 B`, `88.92%`) by `-5.50 pp`. Because `H1` runs percolation on `true_occ` blind to `D_0`, high-`EDT` room-to-room saddles fall in pure-free blocks (already open in `D_0`), while mixed-block saddles are dominated by small low-clearance wall pockets/crevices (`V_1 V_2` inflated by the ~200k main component merging tiny recesses).
2. **Worst-Map Breakdown (`C1`, `BA1`, `DB1`) & Path Stretch:**
   - Across connected pairs at `B_mid`, mean path stretch `L_decoded / L*` is nearly optimal across all selectors (`uniform`: `H_greedy=1.0038`, `H0=1.0047`, `H2b=1.0052`, `H1=1.0064`, `H2a=1.0068`; `octant_balanced`: `1.0061–1.0089`), and `Connectivity% - Nav%` is only `0.3–0.6 pp`. Over `96%` of navigation failures are pure endpoint/component disconnections caused by `4³` coarse inflation, not detour cap (`1.2 L*`) violations.
   - Worst `H1 - H0` maps at `B_mid` uniform: `BA1` (`-7.67 pp`, `83.33%` vs `91.00%`) and `DB1` (`-7.67 pp`, `78.33%` vs `86.00%`).
   - Worst `H_greedy - H1` map at `B_mid`: `C1` (`+14.67 pp` uniform: `91.33%` vs `76.67%`; `+19.67 pp` octant-balanced: `82.67%` vs `63.00%`). On `C1` (`1,271 B`), `H_greedy` achieves `r1=95.0%, r2=87.0%, r3=92.0%` (`200` blocks) vs `H0`'s `83.0%/79.0%/79.0%` (`175` blocks) and `H1`'s `80.0%/77.0%/73.0%` (`141` blocks) — directly capturing multi-room separation induced by `D_0`.
3. **Pareto Dominance of Exact Local-Halo `H_greedy`:**
   - With root-deduplicated local-halo updates (`dist_inf <= 2`), exact 1-step decoded-map greedy runs in `2.22 s/map` at `B_mid` (`1.65x` `H1`'s `1.34 s/map`) and `1.02 s/map` at `B_low` (**faster than `H1`**), while winning `8/8` maps over `H1` at every budget and sampling mode (`+7.75 pp` uniform / `+9.46 pp` octant at `B_mid`; `+11.42 pp` / `+13.67 pp` at `B_high`) and beating `H0` on `8/8` maps at `B_mid` uniform (`+2.83 pp`, `95% CI [+1.37, +5.29]`) with genuine Occupancy IoU inversion (`-0.0169` lower Occ IoU for `+2.83 pp` higher nav success).
   - While `V_1 V_2` weighting slightly outperforms unweighted saddles (`H1 - H2a = +1.29 pp` uniform, `+0.83 pp` octant at `B_mid`), `D_0`-blind `EDT_true` pore-throat percolation is decisively falsified on real 3D architectural maps (`S3_INSUFFICIENT_MARGIN` and `GREEDY_DOMINATED`).

