# R52-C1 Experiment Report (Audit-Calibrated): Finite-Cap Inverse-Temperature Sweep (`β_cap ∈ {50..5000}`) & Raw-Score Training-Class Preference Forensics

- **Audit Status**: **`PASS_WITH_AMENDMENTS`** (`rounds/R52/reviews/R52_audit_C1_codex.md`, `agy-codex --read-only --ephemeral --effort xhigh`, `10m08s`, `0.0` GPU-min; **`max_abs_err = 0.0`** across all `4,252` audited numerical cells, `50/50` sweep rows, `600/600` policy SHA-256 digests, and `90/90` paired CIs; byte-identical `β_cap = 100` parity against `R51-C1` across `20/20` utility arrays; **ZERO `ALOI-CONFIRM` access**). Full binding corrections are documented in `AUDIT_AMENDMENT.md`. Original audited files (`run_r52_c1.py`, `r52_c1_beta_sweep_utilities.npz`, `r52_c1_beta_sweep.csv`, `r52_c1_prototype_forensics.csv`, `r52_c1_summary.json`) are preserved unmodified.
- **Scope**: `ALOI-CALIB` (`N = 100`, 4 query-/head-training-disjoint folds under shared 100-class closed-set gallery) + `COIL-100` (`N = 100` cross-domain head training). Head-training `logit_scale` clamp `[1, 100]` remained unchanged; raw score tensors, fitted heads, and forensic per-object arrays were not persisted (independent real-score replay `NOT_RUN`). **`ALOI-CONFIRM` stays 100% sealed (`0/1`).**
- **Compute**: `1,110.4 s` (**`18.5067` GPU-min** on GPU 2, reconciled in `QUEUE.json`; measured extraction peak `2.18–2.38 GiB`).

---

## 1. Training-Class Error Concentration Forensics (`R51-AUDIT-C1 P1-02`)

Evaluated on raw 100-class cosine score matrices across all `4,800` 3-view (`m7`) and `14,400` 1-view (`m1`) `eval` queries (descriptive uniform conditional wrong-class benchmark = **`50 / 99 = 50.51%`**; forensic top-1 uses deterministic first-index `argmax`, `TrueRank` uses optimistic minimum 100-class rank `1 + count(s > s_true)`, `Unseen50Acc` restricts candidates to the 50 non-training classes `cal_idx ∪ eval_idx`, and `CalCenteredAcc` is a split-specific diagnostic counterfactual with unequal positive-match support across the 25 calibration classes):

| Receiver | `m1 Acc100` | `m1 WrongInTr50` | `m7 Acc100` | **`m7 WrongInTr50`** | `m7 Mean (Med) TrueRank` | `m7 CosShift (max / avg)` | **`m7 Unseen50 Acc`** | `m7 CalCentered Acc100` *(counterfactual)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DINOv2-B_Frozen_FA` | `16.71%` | `52.7%` | `17.23%` | `53.3%` | `18.6 (10.0)` | `-0.0119 / -0.0014` | `24.12%` | `44.35%` |
| `DINOv2-B_QualityGate_3Way` | `16.71%` | `52.7%` | `25.60%` | `53.1%` | `14.9 (6.0)` | `-0.0208 / -0.0016` | `32.83%` | `43.19%` |
| `DINOv2-B_QualityGate_COILtoALOI` | `16.71%` | `52.7%` | `24.33%` | `54.5%` | `15.8 (7.0)` | `-0.0177 / -0.0016` | `32.25%` | `43.98%` |
| **`DINOv2-B_LearnedAttn_3Way`** | `2.71%` | **`99.0%`** | `3.52%` | **`99.4%`** (`4,605/4,631`) | **`9.7 (6.0)`** | **`+0.1265` / `-0.0060`** | **`43.73%`** | `3.62%` |
| `DINOv2-B_LearnedAttn_COILtoALOI` | `20.50%` | `53.5%` | `23.71%` | `57.5%` | `15.8 (5.0)` | `-0.0143 / -0.0005` | `33.71%` | `30.52%` |
| `VGGT-L_Frozen_FA` | `4.56%` | `49.1%` | `4.54%` | `51.4%` | `34.8 (30.0)` | `-0.0001 / -0.0001` | `6.08%` | `37.33%` |
| `VGGT-L_QualityGate_3Way` | `4.56%` | `49.1%` | `5.83%` | `50.6%` | `30.5 (26.0)` | `-0.0001 / -0.0001` | `9.12%` | `35.81%` |
| `VGGT-L_QualityGate_COILtoALOI` | `4.56%` | `49.1%` | `5.75%` | `52.0%` | `31.6 (26.0)` | `-0.0001 / -0.0001` | `9.06%` | `34.27%` |
| **`VGGT-L_LearnedAttn_3Way`** | `10.23%` | **`88.1%`** | `12.15%` | **`88.5%`** (`3,734/4,217`) | **`6.6 (4.0)`** | **`+0.0115` / `-0.0020`** | **`45.00%`** | `11.02%` |
| `VGGT-L_LearnedAttn_COILtoALOI` | `15.60%` | `47.3%` | `18.25%` | `44.6%` | `15.4 (7.0)` | `-0.0025 / -0.0004` | `24.94%` | `22.77%` |

- **Strong Descriptive Evidence Consistent with Prototype Attraction**: On in-domain `LearnedAttn_3Way`, `99.44%` (`DINO`, `>= 98` objects) and `88.55%` (`VGGT`, `>= 79` objects) of 3-view errors land in the 50 head-training classes, with positive `max_train50 − max_unseen50` cosine shifts (`+0.1265` / `+0.0115`) and `41.91% / 42.23%` of those training-class errors rescued upon masking training prototypes (`Unseen50Acc = 43.73% / 45.00%`). Cross-domain `COILtoALOI` substantially lowers designated-partition error concentration (`57.51%` DINO / `44.62%` VGGT, negative cosine shift) without establishing complete elimination or isolating a single causal factor.

---

## 2. Finite-Cap Temperature Sweep Reaching Interior Solutions by `cap = 300` (`R51-AUDIT-C1 P1-03`)

All `120` temperature fits are strictly interior (`0/120` capped) at each tested cap of `300`, `1,000`, and `5,000`. The resulting utilities are numerically stable to approximately `1.1 × 10⁻¹²` nat (`max |Δβ| = 4.33×10⁻¹¹`, `max |Δ(F−St)| = 5.26×10⁻¹⁵`), with 100% identical frozen policy SHA-256 digests and unchanged inferential conclusions. *(Note: VGGT fold 1 has negative `u1 ≈ −0.00652` at caps `300/1000/5000` for FA and both QualityGates, yielding `1` undefined eval fold; geometric bootstrap uses `1,994/2,000` jointly valid draws on VGGT and `2,000/2,000` on DINO.)*

### Complete Paired Contrasts at Interior `β_cap = 5000` (`VGGT-L` vs `DINOv2-B`, Conditional Paired `20,000`-Draw Bootstrap)

| Paired Contrast (`β_cap = 5000`, `0/12` Capped) | `VGGT-DINOv2-L` `[95% CI]` | `DINOv2-B` `[95% CI]` |
|---|---:|---:|
| `LA_COIL − FA`, `u3` (nat) | **`+1.0338 [+0.7415, +1.3293]`** | `+0.3237 [-0.0177, +0.6699]` |
| `QG_COIL − FA`, `u3` (nat) | **`+0.0925 [+0.0624, +0.1241]`** | **`+0.3233 [+0.2504, +0.4020]`** |
| `LA_3Way − FA`, `u3` (nat) | **`+1.5487 [+1.2966, +1.8057]`** | `+0.2555 [-0.0438, +0.5651]` |
| `LA_COIL − FA`, `calMid F−St` (nat) | **`+0.00918 [+0.00296, +0.01531]`** | `+0.00293 [-0.00245, +0.00842]` |
| `LA_3Way − FA`, `calMid F−St` (nat) | **`+0.01237 [+0.00544, +0.01927]`** | `+0.00225 [-0.00288, +0.00784]` |
| `LA_COIL − QG_COIL`, `calMid F−St` (nat) | **`+0.01011 [+0.00436, +0.01624]`** | `+0.00547 [-0.00661, +0.01783]` |
| `LA_COIL − QG_COIL`, `calMid F−6` (nat) | **`+0.00278 [+0.00200, +0.00357]`** | **`+0.00143 [+0.00041, +0.00244]`** |
| `LA_COIL − QG_COIL`, **`ΔK`** *(auditor-verified)* | **`+0.7028 [+0.5145, +0.8943]`** | **`+0.3597 [+0.1304, +0.5877]`** |
| `LA_COIL − QG_COIL`, `eval width` | **`+0.0369 [+0.0161, +0.0846]`** | **`+0.0316 [+0.0199, +0.0491]`** |
| `LA_COIL − QG_COIL`, `eval midpoint` | **`-0.1461 [-0.4809, -0.0765]`** | **`-0.1318 [-0.1952, -0.0897]`** |

- Removing the `β = 100` cap on `VGGT-L` statistically increases geometric separation in `Δwidth` (`+0.01667 [+0.00188, +0.03979]`) and `Δmidpoint` (`−0.07815 [−0.30271, −0.04602]`), while paired cap-5000 minus cap-100 changes in `ΔK`, `Δ(F−St)`, and `Δ(F−6)` cross zero. All `9/9` paired contrasts remain CI-separated on `VGGT-L` and `4/9` geometric/utility/F-6 contrasts on `DINOv2-B` across all 5 caps.
