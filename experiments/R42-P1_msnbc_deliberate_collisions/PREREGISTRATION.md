# Binding Pre-Registration — `R42-P1` (`R42-REV-B7-v1`): Deliberate Feedback Collisions in Sparse History Retrieval

- **Protocol Version**: `R42-REV-B7-v1` (authorized by independent blind review `R42-REV`, `rounds/R42/reviews/R42_adversarial_review.md`, score `32/40 ADVANCE`)
- **Pre-Data Lock Status**: Committed locally together with complete self-verified runner `run_r42_p1.py` and exact `env_lock.txt` SHA-256 **BEFORE downloading or inspecting `msnbc990928.seq.gz`**.
- **Execution Mode**: CPU-only (`0.0` GPU-min), single process, single computational thread (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1` exported in shell prior to Python launch to prevent OpenBLAS multi-thread arena allocation), hard ceiling `<= 600` CPU-seconds and `<= 2.0` GiB peak RSS.
- **Verified Python Runtime & Bit-Exact Python 3.12 RNG Parity**: Executed offline in preinstalled `frozen_visual_py310` (`Python 3.10.12`, `numpy 2.2.6`, `scipy 1.15.3`, `scikit-learn 1.7.2`) because PyPI wheel downloads for Python 3.12 timed out; verified **100% bit-for-bit identical SHA-256** against native `CPython 3.12.8` on all `989,818` shuffled row IDs (`random.Random(420701)`, SHA-256 prefix `e12fbb736afcd361ff09`), all `24,000` test query/erasure bits (`random.Random(420702)`, SHA-256 prefix `6fda63cc84aa7af208d8`), and seeded permutation rows (`420800+r`).

---

## G01 — Scientific Hypothesis & Scope
- **Primary hypothesis**: Under a fixed 5-bit interactive communication schedule (`1` reliable forward profile bit `s`, `1` reverse feedback bit `g_s(q)` erased independently w.p. `e = 0.5`, `3` reliable forward payload bits `m`), source-value-dependent selection of a colliding feedback profile improves exact-match retrieval on real sparse user clickstream histories.
- **Required dual evidence**:
  1. Held-out superiority over independently optimized collision avoidance (`B3`), 5-bit forward task-aware VQ (`B6`), and the validation-selected strongest nonmechanism comparator (`B*`), by at least `delta_min = 1/56` (`>= 215` net paired wins at `N = 12,000`, two-sided exact paired binomial `p_exact < 0.05`).
  2. Positive causal contribution specifically localized to deliberate joint-recovery collisions under the frozen-policy forced-separation intervention (`P5`, `P6`, `P7`).
- **Scope boundary**: Evaluates the structural communication mechanism only; implementation-specific superiority over unrestricted empirical table optimization (`T`) is separately gated by `P8`. No classification, future-click prediction, NLP, or neural generalization claim is authorized.

## G02 — Official Dataset, Licensing, Header-Governed Mapping & Eligibility
- **Official source**: UCI MSNBC.com Anonymous Web Data (Dataset 133, DOI `10.24432/C5390X`, David Heckerman 1999, `https://kdd.ics.uci.edu/databases/msnbc/msnbc990928.seq.gz`, License CC BY 4.0, expected `989,818` user sequences, ~`2.2 MB` compressed).
- **Header validation**: Parse the `% Categories:` header line verbatim; abort if category count `!= 17` or set differs from `{frontpage, news, tech, local, opinion, on-air, misc, weather, msn-news, health, living, business, msn-sports, sports, summary, bbs, travel}`.
- **Frozen name-governed editorial grouping** (names govern; log any ID discrepancy vs published header):
  - `0`: `frontpage`, `summary` (expected IDs `1, 15`)
  - `1`: `news`, `local`, `msn-news` (expected IDs `2, 4, 9`)
  - `2`: `tech`, `business` (expected IDs `3, 12`)
  - `3`: `opinion`, `bbs` (expected IDs `5, 16`)
  - `4`: `on-air`, `misc` (expected IDs `6, 7`)
  - `5`: `weather`, `travel` (expected IDs `8, 17`)
  - `6`: `health`, `living` (expected IDs `10, 11`)
  - `7`: `sports`, `msn-sports` (expected IDs `14, 13`)
- **Per-sequence extraction** on mapped history `(h_1, ..., h_T)`:
  1. Retain repeated consecutive categories.
  2. Inspect `h_1, ..., h_{T-1}` chronologically and select the first two distinct keys `k_1, k_2` (exclude if `T < 2` or fewer than two distinct keys appear in `h_1..h_{T-1}`).
  3. For each selected key `k`, locate the largest `t < T` with `h_t = k` and associate `k` with `h_{t+1}`.
  4. Sort keys numerically so `i < j`, carrying associated values `(a, b)`.
  5. No removal of self-transitions, rare groups, unusual values, or difficult configurations.
- **Independent unit**: One original user sequence (`1..989818` immutable row ID). Reject duplicate row IDs; retain identical sequences belonging to distinct row IDs and report exact-sequence coincidence rates per split.

## G03 — Frozen Splitting & Sealed Holdout Protocol
- **Deterministic shuffle**: Python 3.12 (`random.Random(420701)`) shuffles `1..989818`.
- **Disjoint identifier regions**:
  - Training region: shuffled indices `[0 : 494909)` (`494,909` IDs) -> first `24,000` eligible examples.
  - Validation region: shuffled indices `[494909 : 742363)` (`247,454` IDs) -> first `12,000` eligible examples.
  - Holdout test region: shuffled indices `[742363 : 989818)` (`247,455` IDs) -> first `12,000` eligible examples.
  - Unused observations remain untouched.
- **Strict 3-stage physical seal**:
  - `Stage 1 (ingest)`: Parses archive, validates header/count, builds private split CSVs (`train_split.csv`, `val_split.csv`, `test_holdout_sealed.csv`), outputs ONLY train/val counts and binary `test_sufficient`.
  - `Stage 2 (fit_and_validate)`: Reads ONLY train/val splits, fits all families & baselines, locks `B*` on validation accuracy (ties broken by increasing comparator ID `B0 < B1 < ... < B6`; receiver variant ties broken `native < B8 < B9`), and checks `P1`, `P2`, `P3`. **If `P3` fails, Stage 3 is blocked (`KILL_BEFORE_HOLDOUT`) and `test_holdout_sealed.csv` remains 100% unopened.**
  - `Stage 3 (evaluate_holdout)`: Runs ONCE only if `P1 & P2 & P3` pass. Uses `random.Random(420702)` consuming two `getrandbits(1)` bits per eligible test record in frozen order (`bit0` = query index `0->i, 1->j`; `bit1` = reverse erasure `1->erased, 0->delivered`). Every comparator receives the identical paired realization.

## G04–G06 — Wire Contract, Exact Integer Optimization & Lethal Comparators (`B0–B9`)
- **Wire contract**: `1` reliable forward bit `s in {0,1}`, `1` reverse feedback bit `g_s(q)` erased w.p. `0.5` (sender observes erasure; receiver never observes erasure), `3` reliable forward payload bits `m in {0..7}`; decoder `v_hat = d_s(q, m)`.
- **Frozen policies & fitting** (exact `int64` aggregated training counts over `1,792` source states, `16` initializations × `6` alternating sweeps, exact `16,384` complement-normalized feedback assignments per sweep with lexicographic tie-breaking, retaining highest-scoring training iterate including initialization):
  - `Ref-XOR` (`G05.1`): Fixed analytical XOR `g_s(q) = bit_s(q)`, `d_s(q, m) = m ^ (s*q)`; prefer joint recovery, then separation, then `s=0`; canonical smaller key `i` on erased/uninformative non-joint cases.
  - `P` (`G05.2`): Permutation-row interactive optimizer (`16` starts: `r=0` XOR, `r=1` identity, `r=2..15` `Random(420800+r)` shuffled permutation rows; step 5 uses exact variable-fixing Hungarian algorithm for lexicographically smallest max-weight permutation!).
  - `T` (`G05.3`, also `B7`): Unrestricted table interactive optimizer (`16` starts: `r=0` XOR, `r=1` identity, `r=2..15` alternating random unrestricted (`r` even) and shuffled permutation (`r` odd) via `Random(420800+r)`).
  - `B0`: Receiver-only training conditional mode given queried key `q`.
  - `B1`: Direct-value transmission (`d_s(q, m) = m`; exact optimization over all `16,384` feedback partitions preferring separation, canonical smaller-key payload `m=a` on erased/colliding, evaluated with `native`, `B8` empirical transcript MAP, and `B9` GBDT so most-likely other-value decoding is included).
  - `B2`: Fixed single feedback partition (`g_0 = g_1 = g`, exact search over all `128` normalized partitions) with unrestricted value-dependent header `s` and decoder `d_s(q, m)` (`16` starts × `6` sweeps, `420800+r`).
  - `B3`: Optimized collision avoidance (identical to `T` except forced to select the separating profile whenever `sep(p, 0) != sep(p, 1)`).
  - `B4`: Fixed analytical XOR avoidance (`Ref-XOR^-`).
  - `B5` / `B6`: 4-bit (`16`-row) and 5-bit (`32`-row) forward task-aware VQ (`16` starts × `6` sweeps: `r=0` constant rows `c%8`, `r=1` `GF(8)` affine code attaining `3/4` on uniform for `B6`, `r=2..15` `Random(421000+r)`).
  - `B8`: Add-one smoothed empirical conditional MAP from observed transcript `(s, m, q)` or `(c, q)`, falling back to `B0[q]` on unseen states.
  - `B9`: `GradientBoostingClassifier(n_estimators=40, max_depth=3, learning_rate=0.1, random_state=42)` on binary one-hot transcript features aggregated with exact `sample_weight`.
- **Skew-aware analytical diagnostics**: Compute exact `M_8, M_16, M_32` ceilings on training and validation splits as analytical diagnostics.

## G07–G08 — Binding Pass/Kill Gates (`P1–P9`) & Resource Caps
- **Minimum worthwhile effect**: `delta_min = 1/56` (`0.017857142857`, `>= 215` net wins at `N = 12,000`).
- **Exact paired test**: Two-sided exact binomial `p_exact = min(1, 2 * sum_{k=0}^{min(W,L)} C(W+L, k) 2^{-(W+L)})` (`p = 1` if `W+L = 0`), requiring strictly `p_exact < 0.05` and positive net gain.
- **Gates**:
  - `P1` Data integrity (official archive, valid 17-name header, `989,818` unique rows, `24k/12k/12k` eligible splits).
  - `P2` Nondegenerate retrieval (`>= 2` distinct destination values per key in train; nonzero source mass on 1-separating-profile stratum under `P`).
  - `P3` **Pre-holdout validation headroom**: `p_a * e_a >= 1/56` AND exact two-sided paired binomial power `>= 80%` at `N = 12,000, delta = 1/56` against both `B3` and `B6` (using validation channel-integrated discordance). **Failure kills before opening holdout.**
  - `P4` Holdout superiority: BOTH `P` and `T` beat `B*`, `B3`, and `B6` (each with validation-selected receiver) by `>= 1/56` with `p_exact < 0.05`.
  - `P5` Structural necessity: BOTH `P` and `T` beat their own forced-separation interventions (`P^-`, `T^-`) with `W > L` and `p_exact < 0.05`.
  - `P6` Mechanism localization: For `P`, 100% of positive intervention wins occur on feedback erasure with deliberate joint recovery and `0` successful-feedback losses; for `T`, net gain on deliberate joint-recovery erasure events is strictly positive and separately significant (`p_exact < 0.05`).
  - `P7` Reliable-feedback negative control (`erased = 0` on identical `12,000` test sources/queries): For `P`, forced separation eliminates joint-recovery gain **exact 0** (`W = L = 0`).
  - `P8` Implementation novelty: `P` vs `T` (and receiver variants) on holdout; tie/loss kills specialized-encoder superiority while retaining structural result if `P1–P7` pass.
  - `P9` Reproducibility: Complete frozen-policy tables, seeds, all comparators, paired counts, intervention counts, and CPU/memory accounting (`<= 600` CPU-s, `<= 2` GiB RSS, `0` GPU-min).
