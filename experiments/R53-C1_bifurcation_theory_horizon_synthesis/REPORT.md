# R53-C1 Experiment Report (Versioned Remediation `v2` — Audit-Calibrated): Exact Two-Mechanism Switching Bifurcation Theorem & Cross-Architecture Finite-History / Feedback-Cost / Operating-Weight Phase Diagram (`0.0` GPU-min, Pure CPU)

- **Experiment & Remediation Lineage**: Original `v1` (`run_r53_c1.py`, preserved 100% unmodified) received binding audit verdict **`INVALID_BUG_FOUND`** (`rounds/R53/reviews/R53_audit_C1_codex.md`, `11m12s`, `0.0` GPU-min) due to a factor-of-2 omission (`|K|·TV/32` vs `|K|·TV/64`) in the expected-utility gain theorem & 10 `oracle_mid_gain_nat` cells (`P0-01/02`), `193` floating-point tie flips in the Markov sliding-window comparator (`P1-01`), and `P1-02..P1-08` scientific qualifications. Versioned remediation **`run_r53_c1_v2.py`** (`v2/`, `233.19 s` CPU, **`0.0` A800 GPU-min**) passed independent re-audit **`R53-AUDIT-C1-v2`** (`rounds/R53/reviews/R53_audit_C1_v2_codex.md`, `9m08s`, `0.0` GPU-min, **`PASS_WITH_AMENDMENTS`**, **`max_abs_err = 0.0`** across all `20,844` numeric cells in `8` `v2` CSVs and all `385` table / `64` prose entries); all remaining mathematical and documentary amendments are incorporated below and in `AUDIT_AMENDMENT.md`.
- **Provenance & Holdout Isolation**: Reads ONLY audited `R52-C1` interior (`β_cap = 5000`, `0/12` capped) utility archive `r52_c1_beta_sweep_utilities.npz` (SHA-256 `eb75725de46b117b880203c015a3c8842371c014da8b90cfdbfd8559125b05b1`). **`ALOI-CONFIRM` (`0/1`), `COCO` confirm (`0/128`), and `18/18` historical holdouts remain 100% sealed.**
- **Estimation-Layer Taxonomy (`P1-07`)**: (1) *Exact rational arithmetic* (`Fraction`): switching roots, $K$, $W$, $w_{\text{mid}}$, derivatives, `TV_H` tables across `20` evaluated horizons (`H ∈ {1..16, 24, 32, 48, 64}`; `Six` covers every integer `1..16`), `8,547` gain-law checks, and `O(log N)` bisect policy solver; (2) *Binary64 floating-point*: per-object utility evaluations over archived `R52-C1` `float64` arrays; (3) *Conditional pointwise bootstrap* (`BOOT_SEED=20261234`, `20,000` paired object draws, SHA-256 prefix `6eea5b47fda8be34`, conditioning on fitted heads/temperatures/frozen policies and retrospective pooled `BestFixedEval`, without simultaneous multiplicity adjustment across grid/horizon tables); (4) *Finite-trajectory Monte Carlo*: `5` Markov switching trajectories (`ρ_stay ∈ {0.99, 0.98, 0.95, 0.90, 0.80}`, `200,000` retained steps + `5,000` burn-in, seeds `5302..5306`, exact integer window-tie LUT).

---

## 1. Exact Zero-Symmetry-Assumption Two-Mechanism Bifurcation Theorem (`P0-01`, `P0-02`, `P1-02`)

For ANY arbitrary normalized 8-mask utility vector $u \in \mathbb{R}^8$ ($u_0 = 0$) and ANY view pair `plabel ∈ {110, 101, 011}` with auxiliary singleton mask $m_b$, pair singletons $(s_1, s_2)$, and pair-both mask $m_p$, define the pair-aligned marginals (requiring **zero view-symmetry assumption**):
$$a \equiv u_{\text{aux}} = u_{m_b}, \qquad b \equiv \bar{\Delta}_2 = \tfrac{1}{2}\big((u_{s_1 \cup m_b} - u_{s_1}) + (u_{s_2 \cup m_b} - u_{s_2})\big), \qquad c \equiv \Delta_3 = u_{111} - u_{m_p}.$$
Under the equal-1st/2nd-moment erasure law pair $P_E = \frac{1}{32}(11,1,1,3,1,3,3,9)$ vs $P_O = \frac{1}{32}(9,3,3,1,3,1,1,11)$ with equal environment prior $\Pr(E)=\Pr(O)=1/2$ and valid positive slope $a/2 > 10^{-12}$ (harmonized with `exact_policy_core_v2.py`):
1. **Exact Roots, Signed Width, Midpoint & Centered Action Difference**:
   $$K = a - 2b + c, \qquad w_E = \frac{a + 6b + 9c}{16a}, \qquad w_O = \frac{3a + 2b + 11c}{16a}, \qquad W \equiv w_O - w_E = \frac{K}{8a}, \qquad w_{\text{mid}} = \frac{a + 2b + 5c}{8a},$$
   $$\Delta_O(w_{\text{mid}}) = -\Delta_E(w_{\text{mid}}) = \frac{K}{32}.$$
2. **Exact Equal-Prior Centered-Midpoint Finite-Horizon Gain Law (Corrected `P0-01/02`)**:
   $$G_{\mathcal{S}}^*(H) \equiv U_{\mathcal{S}}^*(H) - U_{\text{Static}}(w_{\text{mid}}) = \frac{|K|}{64}\,\mathrm{TV}\!\left(P_{E,\mathcal{S}}^{(H)},\, P_{O,\mathcal{S}}^{(H)}\right), \qquad G_{\text{Oracle}}^* = \frac{|K|}{64}.$$
   *(Unit-utility verification: $u_0=0, u_{1..7}=1 \Rightarrow K=1, w_{\text{mid}}=1/8, U_{\text{Static}}=11/16, U_{\text{Oracle}}=45/64, G_{\text{Oracle}}^*=1/64$.)*
3. **Exact Partial Derivatives & Qualified Corollaries (`P1-02`)**:
   $$\nabla_{(a,b,c)} W = \left(\frac{2b-c}{8a^2},\, -\frac{1}{4a},\, \frac{1}{8a}\right), \qquad \nabla_{(a,b,c)} w_{\text{mid}} = \left(-\frac{2b+5c}{8a^2},\, \frac{1}{4a},\, \frac{5}{8a}\right).$$
   - **Pure Multi-View Enhancement (`δa = 0`)**: Decreases signed $K$ and signed $W$ iff $\delta c < 2\,\delta b$, and increases $w_{\text{mid}}$ iff $2\,\delta b + 5\,\delta c > 0$. At fixed $a$, absolute magnitude $|K|$ (and $|W|$) shrinks iff $\delta K (2K + \delta K) < 0$ (which can occur even across a sign crossing, e.g., $a=1, c=0, b: 0 \to 3/4 \implies K: 1 \to -1/2, |W|: 1/8 \to 1/16$); $K > 0$ denotes positive signed switching width, not submodularity.
   - **Exact Proportional Scaling (Mathematical Idealization)**: $(a, b, c) \mapsto \alpha(a, b, c)$ ($\alpha > 1$) leaves $(W, w_{\text{mid}})$ invariant while scaling $K$ and $G_{\mathcal{S}}^*(H)$ by $\alpha$. Empirical `LearnedAttn` lifts are non-proportional (e.g., `VGGT LA_COIL` vs `Frozen_FA` multiplies $(a, b, c)$ by `(5.93×, 44.41×, 52.21×)`, lifting $a$ strongly alongside $b, c$ rather than fixing $b/a, c/a$).
   - **Constrained Iso-$u_3$ Special Case**: Singleton symmetry together with the pair-utility identity $u_{m_p} = \frac{1}{2}(u_{s_1\cup m_b} + u_{s_2\cup m_b})$ (violated by up to `0.009101 nat` on archived pooled receivers, logged as `pair_sym_gap_nat` in `v2`) establish the constrained identity $b = U - a - c$ ($U = u_{111}$). Under that constrained identity with $(U, c)$ held fixed, $\partial K/\partial a = 3$, $\partial W/\partial a = (2U - 3c)/(8a^2)$ ($>0$ iff $2U > 3c$), and $\partial w_{\text{mid}}/\partial a = -(2U + 3c)/(8a^2)$ ($<0$ iff $2U + 3c > 0$).
- **Exhaustive Rational Verification**: Verified across all `240` (`10` receivers × `4` folds × `2` splits × `3` pairs) cases — **`231/231` valid geometries (`9/9` invalid `VGGT-L` fold-1 cases matched) AND `8,547 / 8,547` (`231 × 37` channel/statistic settings) exact `Fraction` expected-gain identities matched with `0` rational error (`max_float_diff = 0.000e+00`)**.

| Receiver (`β_cap = 5000`, `plabel = 110`) | `u_aux` | `d2_bar` | `d3` | `K` | **`|K|/64` Oracle Gain (nat)** | `eval_width` | `eval_w_mid` | `pair_sym_gap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DINOv2-B_Frozen_FA` | `0.79645` | `0.09203` | `0.03311` | `0.64550` | **`0.010086`** | `0.10131` | `0.17987` | `0.001250` |
| `DINOv2-B_QualityGate_3Way` | `0.79645` | `0.34429` | `0.19174` | `0.29961` | **`0.004681`** | `0.04702` | `0.38353` | `0.002631` |
| `DINOv2-B_QualityGate_COILtoALOI` | `0.79645` | `0.28583` | `0.16058` | `0.38537` | **`0.006021`** | `0.06048` | `0.34073` | `0.000760` |
| `DINOv2-B_LearnedAttn_3Way` | `0.99528` | `0.13279` | `0.05250` | `0.78220` | **`0.012222`** | `0.09824` | `0.19132` | `0.004688` |
| `DINOv2-B_LearnedAttn_COILtoALOI` | `1.01109` | `0.16743` | `0.06879` | `0.74503` | **`0.011641`** | `0.09211` | `0.20892` | `0.003277` |
| `VGGT-DINOv2-L_Frozen_FA` | `0.17071` | `0.00325` | `0.00117` | `0.16538` | **`0.002584`** | `0.12110` | `0.13405` | `0.000078` |
| `VGGT-DINOv2-L_QualityGate_3Way` | `0.17071` | `0.07655` | `0.04883` | `0.06644` | **`0.001038`** | `0.04865` | `0.41587` | `0.001353` |
| `VGGT-DINOv2-L_QualityGate_COILtoALOI` | `0.17071` | `0.06198` | `0.03516` | `0.08190` | **`0.001280`** | `0.05997` | `0.34448` | `0.000263` |
| `VGGT-DINOv2-L_LearnedAttn_3Way` | `1.50983` | `0.16241` | `0.05582` | `1.24083` | **`0.019388`** | `0.10273` | `0.17500` | `0.004302` |
| `VGGT-DINOv2-L_LearnedAttn_COILtoALOI` | `1.01243` | `0.14440` | `0.06110` | `0.78472` | **`0.012261`** | `0.09689` | `0.19838` | `0.009101` |

---

## 2. Exact Universal Channel-Law Total Variation Curves (`20` Evaluated Horizons `H ∈ {1..16, 24, 32, 48, 64}`; All Integers `1..16` for `Six`, `P1-04`, `P1-08`)

Because $P_O(h)/P_E(h) = (11/9)^{N_3-N_0} 3^{N_1-N_2}$, `(N3-N0, N1-N2)` is lossless for full-history binary environment inference (`100%` exact `Fraction` parity with 8-mask `epc2` verified for all `H = 1..16`). Among all integer horizons `1..16`, `Six` reaches its exact maximum at **`H = 9` (`0.575187`)** (and `0.570926` at `H = 12`, `0.563393` at `H = 16`); asymptotic `Six` behavior for `H > 16` is uncomputed and no saturation claim is made. **Failed pre-run design predictions (`P1-08`)**: `D/Full > 96%` failed at `H = 4` (`92.78%`) and `H = 8` (`95.58%`), and `E/Full < 30%` failed at `H = 16` (`30.39%`).

| Horizon $H$ | $\mathrm{TV}_H^{\text{Full}}$ | $\mathrm{TV}_H^{D}$ (`D=N1−N2`) | `D / Full` | $\mathrm{TV}_H^{E}$ (`E=N3−N0`) | $\mathrm{TV}_H^{\text{Six}}$ (`H=1..16`) | `D` Bits vs `Full` Bits |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.250000` | `0.187500` | `75.00%` | `0.062500` (`25.0%`) | `0.250000` | `2` vs `2` |
| `2` | `0.343750` | `0.304688` | `88.64%` | `0.085938` (`25.0%`) | `0.343750` | `3` vs `4` |
| `4` | `0.487305` | `0.452133` | `92.78%` | `0.123703` (`25.4%`) | `0.480713` | `4` vs `5` |
| `8` | `0.650116` | `0.621395` | `95.58%` | `0.175713` (`27.0%`) | `0.568111` | `5` vs `7` |
| `9` | `0.681256` | `0.651375` | `95.61%` | `0.186360` (`27.4%`) | **`0.575187`** | `5` vs `7` |
| `10` | `0.704497` | `0.678207` | `96.27%` | `0.196392` (`27.9%`) | `0.573200` | `5` vs `7` |
| `11` | `0.729388` | `0.702377` | `96.30%` | `0.205898` (`28.2%`) | `0.574672` | `5` vs `8` |
| `12` | `0.748412` | `0.724260` | `96.77%` | `0.214947` (`28.7%`) | `0.570926` | `5` vs `8` |
| `16` | `0.814643` | `0.794166` | `97.49%` | `0.247549` (`30.4%`) | `0.563393` | `6` vs `9` |
| `24` | `0.895323` | `0.880615` | `98.36%` | `0.301159` (`33.6%`) | *N/A* | `6` vs `10` |
| `32` | `0.939041` | `0.928584` | `98.89%` | `0.345183` (`36.8%`) | *N/A* | `7` vs `11` |
| `48` | `0.978270` | `0.973139` | `99.48%` | `0.416297` (`42.6%`) | *N/A* | `7` vs `12` |
| `64` | `0.991953` | `0.989507` | `99.75%` | `0.473268` (`47.7%`) | *N/A* | `8` vs `13` |

---

## 3. Out-of-Fold Horizon Sweep, Feedback-Cost Deployment Requirements, 1-Bit BSC & Exact-Tie Markov HMM (`P1-01`, `P1-06`)

- **Deployment & Message Accounting (`P1-06`)**: `c_fb^* = 1000·G / B` (mnat per raw message bit, assuming one feedback message per action decision and a linear bit charge excluding FEC/sync/latency/threshold-distribution overhead) carries distinct knowledge locations: **(a) `1`-bit RX action feedback** requires RX to know history, orientation, operating weight/calibrated decision threshold, and synchronized action mapping; **(b) `D`-count (`⌈log2(2H+1)⌉` bits = `6` bits at `H=16`)** and **(c) `Full`-state (`9` bits at `H=16`)** shift calibrated lookup to TX. The `BSC` evaluation corrupts a **`1`-bit action decision** (including the `D`-based decision, NOT a 6-bit `D` packet).

| Receiver (`β_cap = 5000`, fold `calMid`) | `H=4` `F−St` | `H=16` `F−St` (`1b / 6b D / 9b Full` mnat/b) | `Oracle` `F−St` | `Oracle` `F−BestEv` | `H=16` `1b-BSC ε=0.20` | `Causal HMM ρ=0.95` |
|---|---:|---:|---:|---:|---:|---:|
| `DINOv2-B_Frozen_FA` | **`+0.00424*`** | **`+0.00746*`** (`7.46 / 1.22 / 0.83`) | **`+0.00931*`** | **`+0.00931*`** | **`+0.00417*`** | **`+0.00374*`** |
| `DINOv2-B_QualityGate_COILtoALOI` | `+0.00294` *(NS)* | `+0.00491` *(NS)* (`4.91 / 0.80 / 0.55`) | `+0.00603` *(NS)* | `+0.00601` *(NS)* | `+0.00295` *(NS)* | `+0.00270` *(NS)* |
| `DINOv2-B_LearnedAttn_COILtoALOI` | **`+0.00648*`** | **`+0.01039*`** (`10.39 / 1.68 / 1.15`) | **`+0.01256*`** | **`+0.01072*`** | **`+0.00660*`** | **`+0.00612*`** |
| `VGGT-DINOv2-L_Frozen_FA` | **`+0.00129*`** | **`+0.00214*`** (`2.14 / 0.35 / 0.24`) | **`+0.00262*`** | **`+0.00255*`** | **`+0.00130*`** | **`+0.00119*`** |
| `VGGT-DINOv2-L_QualityGate_COILtoALOI` | `+0.00077` *(NS)* | `+0.00121` *(NS)* (`1.21 / 0.20 / 0.13`) | `+0.00145` *(NS)* | `+0.00111` *(NS)* | `+0.00079` *(NS)* | `+0.00074` *(NS)* |
| `VGGT-DINOv2-L_LearnedAttn_COILtoALOI` | **`+0.00716*`** | **`+0.01132*`** (`11.32 / 1.83 / 1.26`) | **`+0.01361*`** | **`+0.01091*`** | **`+0.00733*`** | **`+0.00683*`** |

- **Paired Receiver-Specific `calMid` Horizon Contrasts (`LA_COIL − QG_COIL`, conditional pointwise 95% CIs)**: On `VGGT-L`, `Δ(Full − Static)` is CI > 0 across all `H = 4` (`+0.00639 [+0.00169, +0.01142]`) through `Oracle` (`+0.01217 [+0.00591, +0.01888]`), and `Δ(Full − BestEv)` is CI > 0 for all `H >= 8` (`+0.00589*` → `+0.00980*`). On `DINOv2-B`, point estimates are positive (`+0.00354` → `+0.00653`) with CIs crossing zero at all horizons (inconclusive). Because each receiver is evaluated at its own calibration midpoint, these contrasts do not by themselves establish a common-weight causal architecture effect (`P1-08`).
- **Markov Sliding-Window Tie Fix (`P1-01`) & Low-Variance `VGGT FA` Note**: Exact integer `(E, D)` window-tie evaluation (`0` tie flips across all `26,144` exact zero-LLR ties in seeds `5302..5306`) preserves all positivity classifications; `VGGT-L Frozen_FA` retains tiny low-variance CI-positive causal HMM gains down to `ρ_stay = 0.80` (`+0.00053 [+0.00023, +0.00082]`). Note that bootstrap CIs condition on the realized `200,000`-step trajectory action rates and exclude trajectory Monte Carlo variance.

---

## 4. Operating-Weight Phase Diagram (`97` Points, `H = 16`) & Multi-Factor `QualityGate` Stress-Test (`P1-03`)

We **do NOT claim generalized annihilation** of higher-order adaptation under `QualityGate`. Instead, the `v2` diagnostics establish three calibrated facts:
1. **Zero CI-Positive `Full − BestFixedEval` on `[0.020, 0.500]` (`0/97` across all 4 `QualityGate` receivers)**: Across `w ∈ [0.310, 0.370]`, combined `QualityGate_COIL` point estimates for `Full − BestFixedEval` range from **`-0.006277` to `-0.000213` nat**, whereas all 6 `Frozen_FA` and `LearnedAttn` receivers exhibit contiguous CI-positive `Full − BestFixedEval` domes (`7–22` grid points; peaks ranging from **`+0.002064`** on `VGGT Frozen_FA` to **`+0.015289`** on `VGGT LA_3Way`).
2. **Fold-Calibrated `Static(cal)` & Direct Environment-Information-Value Diagnostic (`U_Full − U_MargMatchedRandom`)**: Against fold-calibrated `Static(cal)`, `QualityGate` DOES achieve `2–7/97` CI-positive grid points (often driven by single active folds). More sharply, removing action-mix shift via a marginal-matched environment-independent randomized comparator reveals **detectable pure environment-dependent information value on BOTH `DINO` `QualityGate` variants** (`3Way`: `+0.003814 [+0.001613, +0.006055]`, `COIL`: `+0.004905 [+0.002558, +0.007270]`), while `VGGT` `QualityGate` remains indistinguishable from zero (`+0.000534 [−0.000733, +0.001741]`, `+0.001042 [−0.000282, +0.002293]`).
3. **Multi-Factor Interpretation, Oracle-Weight & Variance Diagnostics, and Descriptive Disjoint `D − Six` Regions**: `QualityGate`'s `0/97` `Full − BestFixedEval` result is consistent with three contributing factors: (i) **calibration midpoint mismatch** (`calMidSD = 0.0477–0.1257` vs `0.0157–0.0180` on `LearnedAttn_COIL`, exceeding compressed half-width `0.0235–0.0302`), (ii) **within-fold object heterogeneity** at `N = 100`, and (iii) **retrospective pooled `BestFixedEval` comparison**. Auditor-verified stress tests confirm that even granting a matched evaluation-informed oracle midpoint yields CIs crossing zero on all 4 `QualityGate` variants, while within-fold object variation accounts for `90.39%–94.59%` of observed `Full − Static` variance:
   - `DINO QG 3Way`: matched oracle-weight `H=16` gain `+0.003814 [−0.011309, +0.019172]` (`90.39%` within-fold variance share)
   - `DINO QG COIL`: `+0.004905 [−0.008402, +0.018059]` (`92.76%` within-fold variance share)
   - `VGGT QG 3Way`: `+0.000846 [−0.007309, +0.008401]` (`94.59%` within-fold variance share)
   - `VGGT QG COIL`: `+0.001042 [−0.005717, +0.007307]` (`93.49%` within-fold variance share)
   On `D − Six > 0` (CI > 0), `LA_COIL` (`[0.190, 0.240]` DINO / `[0.180, 0.235]` VGGT) and `QG_COIL` (`9` points in `3` separated runs on DINO within `[0.270, 0.380]`; `5` points in `3` separated runs on VGGT within `[0.275, 0.335]`) occupy **100% disjoint evaluated grid sets** on both backbones.

| Receiver (`β_cap = 5000`, `H = 16`) | `F−BestEv > 0` (`n/97`) | `F−Static(cal) > 0` (`n/97`) | `D−Six > 0` (`n/97`, runs) | `H=16` InfoGain `Full−MargRand` `[95% CI]` | `calMid` Pop SD |
|---|---:|---:|---|---:|---:|
| `DINOv2-B_Frozen_FA` | `12/97` | `12/97` | `15/97` (`[0.145,0.215]`) | **`+0.008216*`** `[+0.005910, +0.010551]` | `0.01564` |
| `DINOv2-B_QualityGate_3Way` | `0/97` | `3/97` | `9/97` (`[0.290,0.295], [0.360,0.365], [0.405,0.405], [0.460,0.475]`) | **`+0.003814*`** `[+0.001613, +0.006055]` | `0.06866` |
| `DINOv2-B_QualityGate_COILtoALOI` | `0/97` | `7/97` | `9/97` (`[0.270,0.290], [0.340,0.340], [0.370,0.380]`) | **`+0.004905*`** `[+0.002558, +0.007270]` | `0.04768` |
| `DINOv2-B_LearnedAttn_3Way` | `11/97` | `11/97` | `14/97` (`[0.160,0.225]`) | **`+0.009956*`** `[+0.008259, +0.011771]` | `0.01412` |
| `DINOv2-B_LearnedAttn_COILtoALOI` | `8/97` | `8/97` | `11/97` (`[0.190,0.240]`) | **`+0.009483*`** `[+0.007012, +0.011996]` | `0.01571` |
| `VGGT-DINOv2-L_Frozen_FA` | `22/97` | `22/97` | `22/97` (`[0.080,0.185]`) | **`+0.002105*`** `[+0.000616, +0.003561]` | `0.00043` |
| `VGGT-DINOv2-L_QualityGate_3Way` | `0/97` | `2/97` | `5/97` (`[0.345,0.350], [0.360,0.360], [0.400,0.405]`) | `+0.000534` `[-0.000733, +0.001741]` | `0.12571` |
| `VGGT-DINOv2-L_QualityGate_COILtoALOI` | `0/97` | `6/97` | `5/97` (`[0.275,0.275], [0.285,0.295], [0.335,0.335]`) | `+0.001042` `[-0.000282, +0.002293]` | `0.08780` |
| `VGGT-DINOv2-L_LearnedAttn_3Way` | `12/97` | `12/97` | `15/97` (`[0.140,0.210]`) | **`+0.015794*`** `[+0.013531, +0.018161]` | `0.01259` |
| `VGGT-DINOv2-L_LearnedAttn_COILtoALOI` | `7/97` | `10/97` | `12/97` (`[0.180,0.235]`) | **`+0.009989*`** `[+0.007724, +0.012349]` | `0.01801` |

