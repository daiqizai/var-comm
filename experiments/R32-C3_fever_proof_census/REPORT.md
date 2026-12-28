# R32-C3 Experiment Report — Training-Only Official `FEVER` Proof-Graph Structural Census (`R31-Blind-2`)

- **Experiment ID**: `R32-C3` (Authorized by [R32_adversarial_review.md](../../rounds/R32/reviews/R32_adversarial_review.md) Section 3.3)
- **Final Binding Outcome**: **`CLOSED_FEVER_MOTIF_RARE`**
- **Execution Mode**: Pure CPU (`0.0` GPU-min, `0.1103 / 10.0` core-min total, `29.80 s / 600 s` external supervised wall, `276.3 / 2,048` MiB external peak RSS, single attempt, zero retries)
- **Data Acquisition & Isolation**: Single supervised HTTPS stream of official `https://fever.ai/download/fever/train.jsonl` (`33,024,303 B` body + `507 B` headers = **`33,024,810 B = 31.4949 / 33.0 MiB`**, SHA-256 `eba7e8f87076753f8494718b9a857827af7bf73e76c9e4b75420207d26e588b6`); `FEVER dev/test` untouched, Wikipedia dump unfetched, `0 / 18` locked holdouts touched.

---

## 1. Mandatory 6-Vertex Fixture & `S1` Schema Integrity — PASS

- **Mandatory 6-vertex fixture (`K_{1,2} ⊔ K_{1,2}`)**: Exact rational inclusion–exclusion Shapley matched direct $2^6$ coalition enumeration (`3/10` hubs, `1/10` leaves), exact selectors matched `Exact Shapley = 0.0%` (`tie_robust_failure = True`), `Uniform = 26.6667%`, `Exact Randomized = 32.0000%`, `Score Diversification = 50.0000%`, `Oracle = 100.0000%`, and exact multinomial matched noisy control reproduced all 6 registered `R32-REV` checkpoints (`M=1: 32.000000%`, `M=2: 32.000000%`, `M=5: 29.955200%`, `M=10: 24.6431792%`, `M=20: 15.1845660%`, `M=21: 14.4184315%`) within `< 1e-8`.
- **`S1` Schema Integrity**:
  - Total training claims: **`145,449`** (`145,449` unique claim IDs; `0` duplicates).
  - Label distribution: `SUPPORTS = 80,035`, `REFUTES = 29,775`, `NOT ENOUGH INFO = 35,639` (excluded from verifiable denominator `V`).
  - Verifiable denominator **`V = 109,810`**; quarantined verifiable claims **`Q = 0`** (`0` malformed tuples; zero worst-case ambiguity).

---

## 2. `S2` Canonical Structural Census & Binding Prevalence Stop

Literal JSON-decoded `(page, sent_idx)` evidence conjunctions were collapsed, deduplicated, and strict-superset pruned into minimal annotated evidence antichains $\mathcal{P}$ (no case-folding, redirects, or fuzzy title merging).

| Registered Quantity | Exact Finite-Population Count | Ratio / Threshold | Status |
|---|---:|---|---|
| Verifiable training claims `V` | `109,810` | Denominator (`Q = 0` quarantined) | Verified |
| Multi-minimal-set claims `A` (`|P| >= 2`) | `19,776` (`18.009%` of `V`) | Denominator | Verified |
| Claims `B` with `>= 2` minimal sets of size `>= 2` | `3,273` (`2.981%` of `V`) | Auxiliary denominator | Verified |
| Eligible claims `E_2` / `E_3` | `108,063` / `109,230` | Conditional `S3` scope | Skipped by `S2` |
| Exact 6-vertex `K_{1,2} ⊔ K_{1,2}` motif `T` | **`2`** | `0.01011%` of `A` / `0.00182%` of `V` | Rare |
| **Registered incompatible multi-star family `I_2`** | **`2`** | **`0.01011%` of `A` (`< 1.00%`)**; **`0.00182%` of `V` (`< 0.10%`)** | **STOP (`CLOSED_FEVER_MOTIF_RARE`)** |

- **Exact integer stop checks**: `100 * |I_2| = 200 < 19,776 = |A|` (`98.9×` below threshold) AND `1000 * |I_2| = 2,000 < 109,810 = |V|` (`54.9×` below threshold).
- **`S3` Disposition**: Strictly skipped (`SKIPPED_BY_S2_PREVALENCE_STOP`) per Section 3.3 binding rule.

---

## 3. `S4` Bipartite Component Dependence & Bootstrap Sensitivity (`PCG64`, `seed = 3203`, `2,000` Draws)

Constructing the claim–page bipartite connected components across all `109,810` verifiable claims using all `12,549` valid annotated pages **before** strict-superset pruning yields **`777` connected components** (ordered by smallest claim ID):
- Component size distribution: `min = 14`, `median = 26.0`, `p90 = 56.0`, `p99 = 126.48`, **`max = 83,815`** (`76.33%` of all verifiable claims in a single giant connected component, `min_claim_id = 3`).
- **Extreme concentration**: **Both `2 / 2` motif claims (`100%`) lie inside the single giant component** (`motif_bearing_components = 1 / 777`). Removing the largest component leaves `V = 25,995`, `A = 3,611`, **`I_2 = 0` (`0.00000%`)**!
- **2,000-draw paired component bootstrap (linear 2.5th–97.5th pct)**:
  - `|I_2| / |A| = 0.01011%`, 95% CI **`[0.00000%, 0.01155%]`** (threshold `1.00%`)
  - `|I_2| / |V| = 0.00182%`, 95% CI **`[0.00000%, 0.00217%]`** (threshold `0.10%`)
- **Fresh disk self-replay** from `components_census.csv`: **`max_abs_diff = 0.0 <= 1e-12`**.

---

## 4. Scientific Conclusion & Artifacts

`R31-Blind-2` (the incompatible multi-star Shapley importance paradox on `FEVER`) is **empirically closed** (`CLOSED_FEVER_MOTIF_RARE`): across all `145,449` official training claims, only **2** claims instantiate the incompatible multi-star family (`0.010%` of multi-proof claims, `0.0018%` of verifiable claims, `0` outside the giant component), alongside `R32-REV`'s analytical proof that exact-score multinomial randomization matches every noisy Monte Carlo Shapley distribution exactly.

- Artifacts: `supervisor_r32_c3.py`, `run_r32_c3.py`, `supervisor_receipts.jsonl`, `stage_receipts.jsonl`, `summary.json`, `components_census.csv` (`777` rows), `motif_claims.csv` (`2` rows), `sha256_ledger.json`.
