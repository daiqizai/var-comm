# Round 36 Survivor Challenge Dossier (Cycle 9 · Round 4)

- **Cycle / Round**: Cycle 9 · Round 4 (Targeted Real-Data Challenge of Cycle-9 Top Near-Survivors + Pre-Registration for the 9th Four-Round Advisor Report `R33–R36`)
- **Context**: Rounds 33, 34, and 35 enforced a strict `28/40` admission threshold (`0/7` each round, `0.0` GPU minutes wasted, `0` sealed holdouts opened), filtering `36` independent proposals (`21` blind-reviewed at `--effort xhigh`) down to **two `26/40` mathematically verified Layer-1 frontrunners** plus **one ultra-cheap `20/40` computable-upper-bound screening target**.
- **Objective of Round 36**: Subject these three Cycle-9 frontrunners to **pure-CPU, real-world public-dataset decisive falsification** strictly adhering to `R34-REV` and `R35-REV`'s binding reopening gates, before writing the 9th Four-Round Advisor Report (`R33–R36`). Every candidate uses **zero GPU**, **zero local image/text/speech cache reuse**, **strict independent-unit physical separation of `DEV` vs `SEALED_HOLDOUT`**, and **exact serialized fixed-length bitstreams** checked by an independent `R36-AUDIT` (`--effort xhigh`).

---

## Candidate 1 (`R36-C1`): Hydrological Depression Hierarchies & Subsurface Flood Storage (`R34-Blind-2`, `26/40`, `Math 10/10`)

- **Origin**: [R34_D.md](../../R34/proposals/R34_D.md) & [R34_adversarial_review.md](../../R34/reviews/R34_adversarial_review.md) (`26/40`: `10/5/5/6`).
- **Public Dataset (Fresh, Verified `HTTP/2 200`)**:
  - Official URL: `https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/60s_surface_elev_gtif/ETOPO_2022_v1_60s_N90W180_surface.tif` (`465,969,062` bytes, NOAA Public Domain, 60-arc-second global surface elevation `10800 × 21600` GeoTIFF, natively readable via installed `tifffile` + `numpy`).
- **Independent Source Unit & Holdout Custody**:
  - Partition global land mass (`lat in [-56°, +70°]`, avoiding polar distortion & Antarctica ice sheet) into non-overlapping **geographically separated land macroregions** separated by at least **`2°` (`120` pixels) spatial buffer** in both latitude and longitude!
  - Filter macroregions using ONLY objective public geography/land-fraction rules (predeclared BEFORE looking at flood metrics: e.g. `>= 90%` cells strictly above sea level `z > 0 m` and elevation span `max(z) - min(z) >= 50 m`, eliminating flat ocean/featureless sea tiles).
  - Hash macroregion IDs deterministically (`SHA-256` with fixed salt) into **`DEV`** (`>= 30` buffered macroregions, target `40` macroregions, one `128 × 128` tile per macroregion so macroregion == tile == 100% independent cluster!) and **`SEALED_HOLDOUT`** (remaining buffered macroregions, physically never loaded into memory during R36!).
  - Use exact latitude-corrected spherical cell areas $a(\phi) = R_\oplus^2 \Delta\lambda (\sin(\phi + \Delta\phi/2) - \sin(\phi - \Delta\phi/2))$ (in $\text{km}^2$, normalized per tile) and 4-neighbor connectivity.
- **Query Workload (Fixed Pre-Registration)**:
  - Fixed `64` predetermined inlet coordinates per `128 × 128` tile on a deterministic interior `8 × 8` stratified grid (avoiding artificial tile-border artifacts; sensitivity check with boundary-ring inlets also defined).
  - For each tile, sample paired query set `Q` (`128` queries per tile): stratified across inlet subset sizes $|S| \in \{1, 4, 16, 32\}$ (`32` subsets each) and continuous stage $h$ drawn uniformly on $[q_{0.10}(z), q_{0.95}(z)]$ (plus a dedicated **near-saddle stress stratum** reported separately, never inflating the primary uniform metric!).
- **Exact Serialized Bitstream Competitors (`B in {4,096, 8,192}` bits, 100% charged incl. header, scale, topology, padding; ZERO overflow allowed)**:
  1. **`C1-PROP` (Proposed Minimax Ultrametric Merge Tree + Subsurface Storage Curves)**:
     - Encodes the `64`-terminal bottleneck MST (Prüfer `372` bits + quantized `127` terminal birth & merge heights) + piecewise-linear / monotone-increment compressed per-inlet (and post-merge pooled!) curves $F_s(h)$ with adaptive knot allocation fitted strictly inside the tile's own budget (all adaptive knots/scales charged in exact bits!).
  2. **`C1-COMP-FIXED` (`R34-REV` Lethal Baseline 1 — Direct Component-Volume Prüfer-MST Table)**:
     - Exact `R34-REV` Section 2.2.5 construction: `372` bits Prüfer + `127 * ceil(log2(K+1))` bits activations + `64 * K * q` bits quantized component volumes (`K=4, q=13 -> 4,081 <= 4,096` bits; `K=8, q=14 -> 8,048 <= 8,192` bits) with linear/monotone interpolation for off-grid $h$.
  3. **`C1-COMP-ADAPT` (`R34-REV` Lethal Baseline 2 — Improved Vanishing-Component / Monotone-Delta Component-Volume Tree)**:
     - Upgrades `C1-COMP-FIXED` by charging a per-tile quantile stage grid (`K` quantized stages), pooling merged components immediately so only active components at each stage carry volume bits, and encoding monotone stage-to-stage volume increments with exact serialized bit packing `<= 4,096 / 8,192` bits!
  4. **`C1-DEM-REPLAY` (`R34-REV` Lethal Baseline 3 — Compressed DEM Source Replay)**:
     - Compresses the `128 × 128` elevation raster itself strictly within `<= 4,096` (`0.25 bpp`) and `<= 8,192` (`0.50 bpp`) bits via (a) 2D DCT quantized top-$M$ coefficients + `zlib` bitstream (binary-searched quantization step so exact serialized bytes `<= B/8`) AND (b) multi-level Haar wavelet / downsampled bicubic + residual quantized + `zlib` bitstream, then runs the exact same flood-fill evaluator on $\hat{z}$!
  5. **`C1-ACT-ONLY` (Activation-Only Ablation)**:
     - Reallocates storage bits to higher-resolution connectivity/activation heights (`c_x` only, assuming zero subsurface storage below activation) to directly isolate subsurface storage value.
- **Exact Mechanism Knockout**:
  - Construct paired transformed terrain $z'_x = c_x = \min_{i \in \mathcal{I}} d(i, x)$ on every dev tile, verify `max |d'(i,x) - d(i,x)| == 0`, re-run ALL codecs at identical `4,096 / 8,192` bits, and measure attenuation of incremental improvement!
- **Primary Metrics & Binding `R34-REV` Pass/Kill Gates**:
  - Primary metric: Aggregate normalized MAE per independent macroregion $g$:
    $$\mathrm{NMAE}_g = \frac{\sum_{q \in g} |\widehat{V}_q - V_q|}{\sum_{q \in g} V_q}$$
    (excluding completely dry regions with $\sum_{q \in g} V_q = 0$, logged explicitly).
  - **Stage-1 Diagnostic Gate**: Mean hidden-storage fraction $\frac{\sum_{q\in g} D_q}{\sum_{q\in g} V_q} \ge 10\%$ across dev macroregions.
  - **Stage-2 Rate-Distortion Gate**: At BOTH `4,096` and `8,192` bits, `>= 15%` relative NMAE reduction over `min(C1-COMP-FIXED, C1-COMP-ADAPT, C1-DEM-REPLAY)` with 1-sided 95% paired cluster-bootstrap (`10,000` resamples over macroregions) LCB `> 5%`.
  - **Stage-3 Knockout Gate**: Under $z'_x = c_x$, incremental gain over the strongest activation-only / component baseline attenuates by `>= 70%`.
  - **Kill Condition**: Mark `FALSIFIED_REAL_DATA` if hidden storage `< 10%`, OR strongest baseline ties within `5%` (or beats `C1-PROP`), OR knockout fails `< 70%`.

---

## Candidate 2 (`R36-C2`): Exact Contiguous-Range (`Q_1`) Compression vs Single-Hole (`Q_2`) Generalization (`R35-Blind-1`, `26/40`)

- **Origin**: [R35_D.md](../../R35/proposals/R35_D.md) & [R35_adversarial_review.md](../../R35/reviews/R35_adversarial_review.md) (`26/40`: `9/5/5/7`).
- **Public Dataset (Fresh, Verified `HTTP 200`)**:
  - Official URL: `https://zenodo.org/records/20525554/files/fluvius_wide_format.csv` (`89,220,000` bytes / `89.22 MB`, CC-BY-4.0, `1,300` real Belgian residential hourly electricity meters × `8,760` hours; explicitly exclude any synthetic files).
- **Independent Source Unit & Holdout Custody**:
  - Independent source unit = **household meter** (`1,300` unique meter columns).
  - Deterministically hash meter IDs (`SHA-256` with fixed salt) into:
    - **`TRAIN_FIT`** (`260` meters — used ONLY to fit shared conditional tie-breakers, empirical tree distributions, PCA bases, and quantizers),
    - **`DEV_EVAL`** (`390` meters — `>= 200` required by `R35-REV`! Used for all R36 paired evaluations & cluster bootstrap),
    - **`SEALED_HOLDOUT`** (`650` meters — physically dropped immediately upon reading header; ZERO bytes decoded or inspected during R36!).
  - Partition each meter's `8,760` hours into `121` non-overlapping `72`-hour (`3`-day) blocks (dropping the trailing `48` hours). Break exact ties deterministically by earlier timestamp. Also perform a **shared-calendar/weather sensitivity check** stratifying across 4 seasons / disjoint 13-week quarters!
- **Exact Serialized Frame Contract (`152` bits total = `18`-bit fixed header + `134`-bit payload; ZERO uncharged side information)**:
  - Evaluate ALL methods on BOTH:
    - **`Q_2` Primary Metric**: Exact pairwise ranking error across all $\binom{72}{2} = 2,556$ index pairs (and separately on real two-window excluded-interval `Q_2(l, a, b, r)` argmax accuracy!), aggregated per household meter!
    - **`Q_1` Constraint Metric**: Exact contiguous-range argmax error rate across all $\binom{72}{2} = 2,556$ contiguous intervals $[l, r]$ (predeclared constraint from `R35-REV`: lossy candidate MUST satisfy `Q_1` error `<= 5%`, OR we directly map the full `(Q_1 error, Q_2 pair error)` Pareto frontier at `152` bits!).
  - **Mandatory Lethal Competitors at Exact `134` Payload Bits (`152`-bit frame)**:
    1. **`C2-CT-UNIF`**: Enumeratively coded exact Cartesian tree (`134` bits, `0.00%` $Q_1$ error) + uniform random tie-breaking on incomparable pairs.
    2. **`C2-CT-COND` (`R35-REV` Baseline 1)**: Exact Cartesian tree (`134` bits, `0.00%` $Q_1$ error) + **TRAIN_FIT-trained conditional pair decoder** (logistic / empirical pair prior using hour-of-day, day-of-week, subtree sizes, LCA depth, and relative position in tree!).
    3. **`C2-CT-ADAPT` (`R35-REV` Baseline 2 — Source-Adaptive Exact-$Q_1$ Codec)**: Exploits the `B = 2^{134} - C_{72} \approx 2^{130.14}` surplus codewords! Uses a universal prefix/range partition of the `2^{134}` codewords (fitted strictly on `TRAIN_FIT`): guarantees `0.00%` $Q_1$ error for EVERY possible Cartesian tree (`C_{72}` shapes), while allocating `k_T >= 1` extra disambiguation bits to the most probable / highest-incomparability tree shapes (encoding top unresolved cross-subtree comparisons / left-vs-right branch magnitudes!).
    4. **`C2-4BAND` & `C2-4BAND-OPT`**: Proposed `133`-bit `(16,16,16,24)` 4-band ranking + `1` deterministic inversion-orientation bit, AND `R35-REV`'s optimal `134`-bit `(15,17,19,21)` 4-band ranking (plus hybrid `4-band + train-fit within-band tie-breaker`!).
    5. **`C2-REPLAY-SCALAR` (`R35-REV` Baseline 3)**: Direct `134`-bit scalar replay (`8`-bit scale/offset + `54` 2-bit values + `18` 1-bit values at predetermined high-variance hours chosen on `TRAIN_FIT`).
    6. **`C2-REPLAY-DCT-PCA` (`R35-REV` Baseline 4)**: Equal-`134`-bit DCT and `TRAIN_FIT`-fitted PCA + quantized residual source replay (strictly packed to `<= 134` bits, decoded back to $\hat{x}_1,\dots,\hat{x}_{72}$ and queried directly for both $Q_1$ and $Q_2$!).
    7. **`C2-PRIOR-0BIT` (`R35-REV` Baseline 6)**: Zero-payload time-of-day / day-of-week ranking prior fitted on `TRAIN_FIT`.
    8. **`C2-KENDALL-HYBRID` (`R35-REV` Baseline 5)**: Direct Kendall-distortion / top-peak-preserving approximate ranking codec targeting `Q_1 <= 5%` while minimizing `Q_2` pair error within `134` payload bits (e.g., exact top-$k$ peak indices/values + coarse bands for remaining slots, explicitly tuned ONLY on `TRAIN_FIT`!).
- **Decisive Mechanism Intervention**:
  - For every `DEV_EVAL` block, construct the exact **opposing-preorder linear-extension swap** (preserving `100%` of $Q_1$ answers and the exact value multiset!), and compare `C2-CT-COND` vs `C2-4BAND` vs `C2-REPLAY-DCT-PCA` on BOTH synthetic diametral swaps (testing H1 mechanism exactness) and natural unmodified traces (testing H2 calendar/smoothness predictability)!
- **Binding `R35-REV` Pass/Kill Gates**:
  - First compute the $O(n)$ headroom statistics on `DEV_EVAL`: mean tree incomparability $D(T)$ vs Catalan `0.6546` and random permutation `0.8350`, plus two-window incomparability $H_{\rm window}$.
  - At exact `152` serialized bits (`134` payload bits) across `390` independent dev meters (`10,000` meter-cluster bootstrap resamples):
    - Require **`>= 3 pp`** pair-error advantage over the strongest source-adaptive exact-$Q_1$ codec (`min(C2-CT-COND, C2-CT-ADAPT)`), AND
    - Require **`>= 1 pp`** pair-error advantage over the best direct replay / permutation codec (`min(C2-REPLAY-SCALAR, C2-REPLAY-DCT-PCA)`), under the predeclared `Q_1` error constraint `<= 5%`, with positive 1-sided 95% LCB against BOTH!
  - **Kill Condition**: Mark `FALSIFIED_REAL_DATA` if `C2-REPLAY-DCT-PCA` or `C2-CT-COND`/`C2-CT-ADAPT` dominates across both $Q_1$ and $Q_2$, OR if no `Q_1 <= 5%` lossy ranking clears both gates.

---

## Candidate 3 (`R36-C3`): MassBank Europe 2026.03 Assignment-Market Upper-Bound Pre-Screen (`R34-Blind-5`, `20/40`)

- **Origin**: [R34_D.md](../../R34/proposals/R34_D.md) & [R34_adversarial_review.md](../../R34/reviews/R34_adversarial_review.md) Section 2.5.5 (`20/40`: `8/4/3/5`).
- **Public Dataset (Fresh, Verified `HTTP 200`)**:
  - Official URL: `https://zenodo.org/records/19073053/files/MassBank/MassBank-data-2026.03.zip/content` (`239.6 MB`, CC-BY-4.0, `md5:51904e29ee8717756153a8d31726789d`).
- **Independent Source Unit & Holdout Custody**:
  - Parse ONLY experimental MS/MS records with explicit CC-BY / compatible license, valid `CH$LINK: INCHIKEY`, positive-ion polarity (`AC$MASS_SPECTROMETRY: ION_MODE POSITIVE`), valid precursor `MS$FOCUSED_ION: PRECURSOR_M/Z`, and `>= 32` peaks.
  - Group strictly by **first InChIKey block (14-char connectivity block)**.
  - Deterministically hash first-InChIKey blocks (`SHA-256` with fixed salt) into:
    - **`LIB_REF`** (`512` reference blocks — 1 deterministic representative spectrum per block, forming the frozen `512`-spectrum shared library),
    - **`DEV_SCREEN`** (`600` independent dev blocks — `>= 500` required by `R34-REV`! 1 representative spectrum per block),
    - **`SEALED_HOLDOUT`** (all remaining connectivity blocks — ZERO spectra decoded or touched!).
- **Exact Cheap Upper-Bound Computation (`R34-REV` Section 2.5.5 — Pure CPU, Exact `scipy.optimize.linear_sum_assignment`)**:
  - Fixed full-spectrum L2-normalized intensities (exact modified cosine matching with direct + precursor-shifted tolerance `epsilon = 0.02 Da` AND sensitivity check at `0.05 Da`!).
  - Query distribution `Q`: evaluate BOTH (a) **uniform random library queries** (`64` library refs × random peak availability masks `p_avail = 0.70` per dev compound) AND (b) **predeclared high-similarity candidate retrieval workload** (all library references within `|Delta precursor| <= 100 Da` or top-`20` precursor/coarse-screened references — predeclared without peeking at conflict counts, so non-negligible cosine scores are measured fairly!).
  - Compute exact `R34-REV` 1-line upper bound at `k in {8, 18, 38}` peaks (`256 / 512 / 1,024` bits):
    $$\Delta_{\max}(k) = \mathbb{E}_Q\big[U_Q(T_0^{(k)}) - F_Q(T_0^{(k)})\big]$$
    where $T_0^{(k)} = \arg\max_{|T| \le k} \mathbb{E}_Q U_Q(T)$ is the exact independent-utility modular optimum, plus the **exact weighted score mass in bipartite connected components with `>= 3` source peaks**!
- **Binding `R34-REV` Instant Kill / Reopen Gate**:
  - **Instant Kill (`KILL_BY_RELAXED_BOUND`)**: If $\Delta_{\max}(k) < 0.010$ mean score OR `>= 3`-source-peak component weighted score mass `< 5%` on the primary `0.02 Da` workload, STOP IMMEDIATELY — zero wasted codec engineering!
  - **Only if BOTH gates clear (`>= 0.010` AND `>= 5%`)**: Proceed in Stage 2 to full serialized `256 / 512 / 1,024`-bit comparison against static full-matching contribution, pairwise $F^{(2)}$ control, direct `T_0`, and delta-packed source replay, plus capacity-relaxation knockout (`>= 80%` attenuation required)!

---

## Summary of Resource Budget & Custody Commitments for Round 36

| Candidate | Dataset & Size | Independent Unit | `DEV` / `SEALED_HOLDOUT` Split | GPU Budget | CPU Wall Cap | Primary Decisive Question |
|---|---|---|---|---:|---:|---|
| **`R36-C1`** (`R34-Blind-2`, `26/40`) | `NOAA ETOPO 2022` (`465.97 MB`) | `2°`-buffered land macroregion | `>= 30` dev / `>= 30` sealed | `0.0` min | `<= 20` min | Does subsurface flood-storage merge-tree coding beat direct component-volume Prüfer-MST & compressed DEM replay by `>= 15%` NMAE on real terrain? |
| **`R36-C2`** (`R35-Blind-1`, `26/40`) | `MODERATE Fluvius` (`89.22 MB`) | Household meter (`1,300` total) | `260` fit + `390` dev / `650` sealed | `0.0` min | `<= 15` min | Does the verified `16.59 pp` Cartesian-tree minimax separation survive real calendar/autocorrelated electricity loads vs source-adaptive trees & DCT/PCA replay? |
| **`R36-C3`** (`R34-Blind-5`, `20/40`) | `MassBank 2026.03` (`239.6 MB`) | First InChIKey block | `512` lib + `600` dev / rest sealed | `0.0` min | `<= 10` min | Does `MassBank` at `0.02 Da` even clear `R34-REV`'s `>= 0.010` relaxation-gap & `>= 5%` 3-source-component mass upper-bound gate? |

- **Zero GPU Commitment**: Total R36 GPU budget = **`0.0` minutes** (preserving `4.1995 / 6.00` GPU-hours remaining!).
- **Independent Audit Commitment**: Every executed experiment writes immutable per-independent-unit `.csv` / `.jsonl` logs + `SHA-256` artifact hashes + serialized bitstream verification checks (`max_bits <= B`, `0` overflows), audited from raw files by an independent **`R36-AUDIT` (`agy-codex --read-only --ephemeral --effort xhigh`)** before writing `R36_summary_zh.md` and `ADVISOR_REPORT_R33_R36_zh.md`.
