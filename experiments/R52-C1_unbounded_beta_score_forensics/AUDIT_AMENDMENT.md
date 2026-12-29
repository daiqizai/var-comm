# R52-C1 Audit Amendment (`PASS_WITH_AMENDMENTS`)

- **Audited Artifact Package (Preserved 100% Unmodified)**: `experiments/R52-C1_unbounded_beta_score_forensics/{run_r52_c1.py, r52_c1_beta_sweep_utilities.npz, r52_c1_beta_sweep.csv, r52_c1_prototype_forensics.csv, r52_c1_summary.json}`.
- **Independent Forensic Audit**: `rounds/R52/reviews/R52_audit_C1_codex.md` (`agy-codex --read-only --ephemeral --effort xhigh`, `10m08s`, `0.0` GPU-min).
- **Numerical, Parity & Holdout Verification**: **PASS — `max_abs_err = 0.0`** across all `4,252` audited numerical cells (`50/50` sweep rows, `600/600` exact midpoint policy hashes, `200` within-receiver CIs, `90` paired CIs); byte-identical `beta_cap = 100` parity against `R51-C1` across all `20/20` utility arrays (`8,000/8,000` eval utilities, `320/320` cal utilities, `120/120` fitted `β`s); `0/360` saturation at `β_cap ∈ {300, 1000, 5000}`; `7,200/7,200` `ALOI-CALIB` & `7,200/7,200` `COIL-100` verified; **ZERO `ALOI-CONFIRM` access (`0/1` sealed)**.

---

## Binding Scientific, Precision & Reporting Amendments (All 8 Auditor Dispositions Adopted)

1. **Numerical Stability vs Bit-for-Bit Invariance (`P1-01`)**:
   - Withdraw the claim of bit-for-bit identity across `β_cap ∈ {300, 1000, 5000}` (and across all 5 caps on `DINOv2-B`).
   - Exact replacement statement: *All 120 fits are strictly interior (`0/120` capped) at each tested cap of `300`, `1,000`, and `5,000`. Across solver brackets, small binary64 differences remain (`max |Δβ| = 4.33×10⁻¹¹`, `max |Δu_eval| = 1.09×10⁻¹²` nat on VGGT and `1.11×10⁻¹²` on DINO, `max |Δ(Full − Static)| = 5.26×10⁻¹⁵` nat), with 100% identical frozen policy SHA-256 hashes, selected actions, fold classifications, and inferential conclusions.*
2. **Temperature Scope**:
   - Describe `R52-C1` strictly as a **finite-cap sensitivity sweep (`β_cap ∈ {50, 100, 300, 1000, 5000}`) reaching interior solutions by `cap = 300`** across the 10 tested receivers (noting that the head-training `logit_scale` clamp `[1, 100]` inside `train_head_on_objects` remained unchanged).
3. **Prototype Mechanism Calibration (`P1-05`)**:
   - Replace "Direct Forensic Proof" / "Smoking-Gun Confirmation" with **strong descriptive evidence of training-class preference consistent with prototype attraction**: on `m7` 3-view eval queries, `4,605/4,631` (`99.44%`, spanning `>= 98` objects) of `DINO LA_3Way` errors and `3,734/4,217` (`88.55%`, spanning `>= 79` objects) of `VGGT LA_3Way` errors land in the 50 head-training classes, accompanied by positive maximum-score margins (`+0.1265` / `+0.0115`) and rescue of `41.91%` / `42.23%` of training-class errors under restricted `Unseen50` decoding (`+1,930` / `+1,577` queries).
   - Withdraw the claim that `COIL-100` training "completely eliminates" attraction (`DINO LA_COIL` reference-partition error rate is `57.51%`, and `COIL` training also changes object count, optimizer updates, and seeds; further, raw cosine metrics cannot uniquely separate memorization, feature rotation, dispersion, and hubness).
4. **Diagnostic Semantics (`P1-03`, `P1-04`, `P1-06`)**:
   - Correct the conditional uniform null for wrong predictions from `50.0%` to **`50 / 99 = 50.505%`** (50 training classes out of 99 eligible wrong classes; descriptive benchmark only).
   - Disclose deterministic tie-breaking (`np.argmax` first-index vs fractional tie credit in `eval_logprob_utility_nat`), optimistic minimum tied rank (`1 + sum(s > s_true)`, correcting stale code comment), 100-class rank scope for `TrueRank`, and 50-class (`cal_idx ∪ eval_idx`) candidate set for `Unseen50Acc`.
5. **Calibration Centering Confound (`P1-07`)**:
   - Disclose that `cal_class_mean` is estimated on `cal_idx` (`25` objects), where `1/25` of queries are positive matches for calibration classes versus `0` for training/evaluation classes, so subtracting `cal_class_mean` selectively penalizes the 25 calibration candidates. Retain `CalCenteredAcc` (`17.23% → 44.35%` DINO FA; `4.54% → 37.33%` VGGT FA) strictly as a **diagnostic split-specific counterfactual** (not a pure hubness proof).
6. **Statistical Completeness (`P1-02`, Paired `ΔK`, Undefined Folds & Sharpening Scope)**:
   - Report ALL `9` paired contrasts at `β_cap = 5000` for BOTH `VGGT-L` (`9/9` CI > 0) AND `DINOv2-B` (`4/9` CI > 0: `QG_COIL−FA u3`, `LA_COIL−QG_COIL F−6`, `width`, `midpoint`; `LA_COIL−FA u3/F−St` & `LA_3Way−FA u3/F−St` & `LA_COIL−QG_COIL F−St` inconclusive).
   - Add independently verified paired **`ΔK` (`LA_COIL − QG_COIL`, `20,000` draws) at `cap = 5000`**: **`DINOv2-B: +0.359658 [+0.130403, +0.587685]`**, **`VGGT-L: +0.702822 [+0.514496, +0.894313]`** (both positive across all 5 caps!).
   - Disclose that `9/200` eval-fold intervals are undefined (VGGT fold 1 at caps `300/1000/5000` has negative `u1 ≈ −0.00652` for FA and both QualityGates, so `3/4` = 3 in-band + 1 undefined and `1/4` = 1 in-band + 2 out + 1 undefined) and that `VGGT` geometric bootstrap uses `1,994/2,000` jointly valid draws at high caps (`2,000/2,000` on DINO).
   - Restrict the "uncapping sharpens bifurcation" claim strictly to **`Δwidth` (`+0.01667 [+0.00188, +0.03979]`) and `Δmidpoint` (`−0.07815 [−0.30271, −0.04602]`)**; paired cap-5000 minus cap-100 changes in `ΔK`, `Δ(F−St)`, and `Δ(F−6)` cross zero.
7. **Persistence & Inference Scope**:
   - Disclose that raw score tensors, fitted heads, forensic per-object arrays, and tie counts were not persisted (independent real-score forensic replay & temperature refitting `NOT_RUN`; downstream audit verified `max_abs_err = 0.0` from persisted utilities and R51 accuracy arrays). CIs condition on fitted heads, temperatures, frozen policies, and retrospective pooled `BestFixedEval`; repeated views and masks are dependent observations.
8. **Compute Accounting**:
   - Reconcile `QUEUE.json` with exact `R52-C1` usage (**`18.5067` GPU-min** vs initial `10.0` estimate due to `445 s` PFS image read). **ALOI-CONFIRM remains 100% sealed (`0/1`).**
