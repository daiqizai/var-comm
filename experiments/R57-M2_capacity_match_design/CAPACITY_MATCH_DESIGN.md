# Reinforcement 2 Pre-Registration Design — Controlled Receiver Recognition-Capability Matching (`R57-M2`, Audit-Revised)

## 1. Scientific Motivation (Why R55 Alone Cannot Fully Separate Capability vs Information Usage)
In `R55` (`ALOI-BIFURC-CONFIRM`, audited in `experiments/R57-A1_archival_reverify/REPORT.md`), `LearnedAttn_COIL` (`1,052,930` params on `VGGT-L`, `921,602` on `DINOv2-B`; residual cross-view attention applied to all masks `|S| in {1, 2, 3}`) outperformed `QualityGate_COIL` (`180,994` params on `VGGT-L` [`5.82×` smaller], `148,226` on `DINOv2-B` [`6.22×` smaller]; convex-combination scalar gating strictly identity on `|S|=1`) not only in higher-order adaptation (`Δ(Full − Six) = +2.35 / +2.01 mnat`), but also in blind 3-view recognition (`VGGT-L ΔAcc3 = +12.19 [+6.10, +18.58] pp`, `DINOv2-B ΔAcc3 = +10.44 [+3.56, +17.54] pp`, `Δu3 = +0.688 / +0.225 nat`). Because `QualityGate_COIL` had `5.82×–6.22×` fewer parameters and zero residual denoising capacity on `|S|=3`, the R55 comparison confounds:
1. **Overall receiver recognition capability** (higher `Acc3`, `u3`, and parameter capacity), versus
2. **Single-view (`|S|=1`) vs multi-view (`|S| >= 2`) information usage** (how capacity is allocated across arrival cardinalities, which Theorem 2 predicts governs signed width $W_{\text{signed}} = K/(8u_{[1]})$ and midpoint $w_{\text{mid}}$ under controlled utility changes).

We strictly distinguish three distinct notions:
- **Accuracy matching**: `Acc3(Arm B) ≈ Acc3(Arm A)` within a pre-registered equivalence tolerance (using explicit confidence-interval equivalence bounds, NEVER claiming equivalence merely from `p > 0.05`).
- **Utility matching**: calibrated `u3(Arm B) ≈ u3(Arm A)` within a pre-registered tolerance.
- **Mechanism comparison**: comparing `K`, 0-homogeneous width `W = |K|/(8 u_[1])`, signed width `W_signed = K/(8 u_[1])`, midpoint `w_mid`, and `Full − Six` (at both receiver-specific DEV midpoints AND common operating weights) while recording `Acc1`, `u_1`, `Acc3`, and `u_3` differences explicitly.

---

## 2. Two Complementary Paired Interventions (Same Backbone, Same Inputs, DEV-Only Selection)

Both interventions operate on the **exact same frozen backbone embeddings and inputs** — with **ZERO temperature manipulation as a capability proxy**, **ZERO artificial feature/image noise injection**, and **ZERO peeking at evaluation objects**. Parameter-count matching applies strictly to **Intervention 2A**; **Intervention 2B** intentionally varies multi-view fusion parameter count atop a frozen identical single-view branch `f_1`.

### Intervention 2A (Primary Matched-Parameter Pair): Iso-3V `MV-Only-ResidAttn` vs `AllView-ResidAttn-Matched`
Both arms share the **exact `ResidualCrossViewAttentionHead(dim, hidden=256, n_heads=4)` architecture** (identical parameter count and identical multi-view FLOPs on `|S| in {2, 3}`):
$$
z_S(\gamma_1) = \begin{cases}
\mathrm{norm}\!\left(e_i + \gamma_1\,\mathrm{proj\_out}(h_i^{(1)})\right), & |S| = 1, \\[3pt]
\mathrm{norm}\!\left(\sum_{i \in S} w_i e_i + \sum_{i \in S} w_i\,\mathrm{proj\_out}(h_i^{(S)})\right), & |S| \in \{2, 3\}.
\end{cases}
$$
- **Arm A (`MV-Only-ResidAttn`, $\gamma_1 = 0$, trained strictly on masks `{3, 5, 6, 7}`)**: Full matched-parameter cross-view residual attention denoiser on `|S| in {2, 3}`, mathematically identity on `|S| = 1` (`Acc1 == Frozen_FA`, `u1 == Frozen_FA`). Unlike `QualityGate_COIL`, Arm A has full residual denoising capacity on 3 views, lifting its `Acc3` into the high-recognition regime.
- **Arm B (`AllView-ResidAttn-Matched`, $\gamma_1 = 1$, trained on masks `{1..7}`)**: Identical architecture and parameter count, enhancing BOTH `|S| = 1` and `|S| in {2, 3}`.
- **Pre-Registered DEV-Only Selection Algorithm (Deterministic, Zero Eval Peeking)**:
  1. Train Arm A (`MV-Only-ResidAttn`, `18` epochs, `lr = 1.5e-3`, `AdamW wd = 1e-2`, seed `5801`) on `DEV-train`, and record its `Acc3_dev(A)` and `u3_dev(A)` on disjoint `DEV-cal` (`eval` split of `DEV-cal`).
  2. Train Arm B (`AllView-ResidAttn`) on `DEV-train` across a fixed, compact pre-registered training-side grid: checkpoints `epoch ∈ {4, 8, 12, 16, 18}` × single-view loss weight `λ_1 ∈ {1.0, 2.0}` × multi-view dropout `p_drop ∈ {0.10, 0.25}` (`20` deterministic candidate checkpoints, all with identical architecture & parameter count; ZERO temperature scaling or synthetic noise).
  3. On `DEV-cal` ONLY, evaluate `ΔAcc3_dev = Acc3_dev(B) - Acc3_dev(A)`, `Δu3_dev = u3_dev(B) - u3_dev(A)`, and `ΔAcc1_dev = Acc1_dev(B) - Acc1_dev(A)` with paired object-level 95% CIs.
  4. **Eligibility, Complete Deterministic Tie-Breaking, and No-Eligible-Candidate Rule**:
     - Filter first to candidates satisfying BOTH the **mechanism contrast** `ΔAcc1_dev >= +2.0 pp` AND the **DEV Accuracy-Match Target** (`|ΔAcc3_dev| <= 1.5 pp` with paired 95% CI contained inside `[-4.0, +4.0] pp`).
     - Among eligible candidates, select the unique checkpoint minimizing the strict lexicographic tuple `(|ΔAcc3_dev|, |Δu3_dev|, epoch, λ_1, p_drop)` (unique by construction since `(epoch, λ_1, p_drop)` uniquely indexes all 20 grid points).
     - **No-Eligible-Candidate Outcome**: If zero of the 20 candidates satisfy BOTH `ΔAcc1_dev >= +2.0 pp` and the DEV Accuracy-Match Target, Intervention 2A is explicitly recorded as **`DEV_MATCH_TARGET_UNMET`** (NO post-hoc grid expansion on eval!). In that event, we still deterministically freeze the closest contrast-preserving candidate (`ΔAcc1_dev >= +2.0 pp` if any exist, else full 20-grid) minimizing `(|ΔAcc3_dev|, |Δu3_dev|, epoch, λ_1, p_drop)` strictly as an **unmatched sensitivity arm**, and explicitly bound any mechanism-isolation claims accordingly.
- **Pre-Registered Matching Target, Out-of-Sample Check & Causal-Attribution Scope**:
  - **DEV Utility-Match Record**: Separately log `Δu3_dev` and its `95% CI` (`|Δu3_dev| <= 0.05 nat` logged as utility-matched vs utility-unmatched — never conflated with accuracy matching!).
  - **Out-of-Sample Match Check on Blind Evaluation Cohort**: Before interpreting any blind difference in `K, W, w_mid, Full − Six`, we **first** report blind `ΔAcc3_eval` [95% CI], `Δu3_eval` [95% CI], `ΔAcc1_eval` [95% CI], and `Δu1_eval` [95% CI]:
    - If `DEV_MATCH_TARGET_MET` AND blind `|ΔAcc3_eval| <= 2.0 pp` with its 95% CI inside `[-5.0, +5.0] pp`: **3-view accuracy match persisted out-of-sample**. Even in this best case, we explicitly note that matching `Acc3` alone leaves calibrated log-utility `u3`, training trajectory (`epoch`/`λ_1`/`p_drop`), and internal representation differences partially uncontrolled, so Intervention 2A constitutes a **controlled `Acc3`-matched empirical contrast** rather than unconditional causal isolation.
    - If blind `ΔAcc3_eval` drifts outside tolerance (or `DEV_MATCH_TARGET_UNMET`): **retain the result honestly without refitting or sample filtering**, cap mechanism attribution accordingly, and report the paired sensitivity trajectory across the pre-registered DEV checkpoints!

### Intervention 2B (Secondary Exact-Iso-1V Pair): Fixed Identical Single-View Branch `f_1` + Varying Multi-View Fusion
To complement Intervention 2A from the opposite direction (`δa = 0` in Theorem 2):
- Freeze a single `DEV-train`-trained single-view residual encoder `f_1(e)` (`|S| = 1`), AND enforce **identical singleton scoring, identical clean gallery prototypes, and identical DEV-calibrated singleton temperature `β_1`** across all three multi-view heads below — guaranteeing **`ΔAcc1 == 0.000 pp` and `Δu1 == 0.000 nat` identically on EVERY object (both DEV and blind evaluation!)**.
- On top of the exact same `f_1(e_i)` features for `|S| in {2, 3}`, compare three multi-view fusion heads (explicitly noting their **unequal** multi-view parameter counts):
  1. `Fix1V + FeatureAvg` (`0` extra multi-view parameters),
  2. `Fix1V + QualityGate` (`~148K–181K` extra multi-view parameters), vs
  3. `Fix1V + CrossViewAttn` (`~0.92M–1.05M` extra multi-view parameters, operating strictly on `|S| >= 2`).
- **Exact Theorem 2 Prediction (`δa = 0`, Restoring All R53-v2 Qualifications)**:
  At fixed $a = u_{[1]} > 0$ ($\delta a = 0$), exact R53-v2 identities give:
  $$
  \delta K = -2\,\delta b + \delta c, \qquad \delta W_{\text{signed}} = \frac{\delta K}{8a}, \qquad \delta w_{\text{mid}} = \frac{2\,\delta b + 5\,\delta c}{8a}.
  $$
  Therefore, relative to `Fix1V + FeatureAvg`:
  1. **Signed curvature & signed width decrease** ($\delta K < 0$, $\delta W_{\text{signed}} < 0$) **if and only if** $\delta c < 2\,\delta b$;
  2. **Unsigned physical width $W = |K|/(8a)$ compresses** ($\delta W < 0$) **if and only if** $\delta K\,(2K + \delta K) < 0$ (which prevents sign-crossing expansion when $K > 0$ flips to $K' < -K$);
  3. **Switching midpoint shifts rightward** ($\delta w_{\text{mid}} > 0$) **if and only if** $2\,\delta b + 5\,\delta c > 0$.
  Whether `Fix1V + QualityGate` or `Fix1V + CrossViewAttn` improves `Acc3` and `u3` on the new domain is verified separately as an **empirical check**, NOT assumed from $\delta c < 2\delta b$.

---

## 3. Joint Locking & Shared-Cohort Execution Rule (With Reinforcement 1)
Per Section IV.4 of the research directive:
- Reinforcements 1 (Non-Turntable Real Multi-View Transfer) and 2 (Controlled Capability Matching) **share the exact same frozen feature extraction pass and blind evaluation cohort** on the newly qualified non-turntable real-world dataset.
- **Strict Joint-Lock Rule**: Both protocols (all models, DEV-matched checkpoints, DEV temperatures, DEV switching midpoints, common weights, H=16 frozen bitmaps, multiplicity adjustments, and explicit statistical dependence note because both tests share the same blind evaluation objects) MUST be frozen, audited (`GO`), and Plan-A pushed **BEFORE** unsealing the new blind evaluation cohort — followed by **ONE single joint evaluation run** (never peeking at Reinforcement 1 results to design Reinforcement 2!).
- **Forbidden Practices**: No post-hoc regression / log-ratio decomposition claimed as causal share; no temperature scaling as capability control; no artificial noise injection to equalize `Acc3`; no evaluation-set model selection or object dropping.
