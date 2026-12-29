# R43-C1 Independent Forensic Audit

**Binding Verdict — `PASS_WITH_AMENDMENTS`**

The numerical experiment is reproducible. The central equal-prior \(K\) identity survives independent verification. I found no development-data leakage into the R43 receiver or transmission-policy selection algorithms.

However, the report contains **43 incorrect numerical entries**, an incorrect general-prior theorem statement, a floating-point tie-handling defect in the midpoint diagnostics, and several unsupported generalizations. The external weight prescription also lacks independently verifiable pre-registration evidence.

The main experimental results remain usable after the mandatory amendments below.

## 1. Integrity and isolation

| Check | Result |
|---|---|
| R26 ledger | **12/12 PASS**, including all five specified inputs |
| R43 ledger | **6/6 PASS**, including byte counts |
| R43 summary input hashes | **4/4 PASS** |
| Bootstrap matrix SHA-256 | **Exact match** |
| Duplicate FP32 utilities | Maximum difference **0** |
| Locked holdout access paths | **None found** |
| Independent calculation | Specified frozen Python environment, single-threaded, no R43 imports |
| Worktree modifications | **None** |

The R43 ledger omits `REPORT.md`. Its independently computed SHA-256 is `a3e8bac61004d87c3454889b5f1fc2b4ba880bce674998e33f2141b38e9f4267`.

The R43 source reads the four declared R26 data files, their ledger, its own outputs and process-resource metadata. There is no ALOI or historical holdout data-loading path. The zero-holdout fields at lines 1125–1126 are hard-coded declarations, so historical access by unrelated processes cannot be certified from these artifacts alone.

The reported 7.06 s wall, 6.56 s CPU and 98.9 MiB peak agree with the recorded summary.

## 2. Independent recomputation parity

I reconstructed the channel directly using integer probability numerators,

\[
32P_L=(11,1,1,3,1,3,3,9),\qquad
32P_H=(9,3,3,1,3,1,1,11).
\]

I enumerated multinomial counts through recursive integer binomial coefficients, grouped Full histories by reduced exact likelihood ratios, independently grouped Six histories by count tuples, and reconstructed the conditional shuffle distribution.

### Exact H=16 results

| Quantity | Independent result |
|---|---:|
| Multinomial count vectors | 245,157 |
| Six count classes | 194,769 |
| Full likelihood-ratio classes | 289 |
| Six state accuracy | 0.7816965280614067 |
| Full state accuracy | 0.9073213942267314 |
| Total probability, both environments | Exactly 1 |

All match.

### Complete output parity

| Artifact / metric | Rows or cells checked | Maximum absolute difference |
|---|---:|---:|
| `r43_repro_parity.csv` | 576 rows | 3.1086244689504383e−15 |
| `r43_strong_rx_main.csv`, all numeric fields¹ | 27,688 cells | 4.632738637155853e−11 |
| Main numeric fields excluding two derived ratios | 27,428 cells | 5.773159728050814e−15 |
| Main bootstrap CI endpoints | 7,392 cells | 5.773159728050814e−15 |
| `r43_per_seed_strong_rx.csv` | 1,120 rows | 3.1086244689504383e−15 |
| `r43_w_sweep_profiles.csv` | **All 4,800 rows** | 7.281501790412648e−16 |
| Summary selection margins | 24 receiver configurations | 3.9968028886505635e−15 |

¹ Includes reproduction of the original floating-point midpoint decisions. The largest discrepancy is in `Shuffle_removed_pct`. The mathematically consistent tie-rule comparison is discussed below.

All categorical fields, receiver masks, selected pairs, seed counts and missing-value patterns agree under the original numerical conventions.

### Main-table metric breakdown

| Metric | Maximum absolute difference |
|---|---:|
| \(K_{\rm raw}\) | 1.7763568394002505e−15 |
| \(\kappa_3\) | 8.881784197001252e−16 |
| Full utility | 8.881784197001252e−16 |
| Shuffled utility | 8.881784197001252e−16 |
| Six utility | 4.440892098500626e−16 |
| Full − Static | 6.245004513516506e−16 |
| Full − BestFixedDev | 4.996003610813204e−16 |
| Full − Six | 7.042977312465837e−16 |
| Oracle − BestFixedDev | 5.48172618408671e−16 |
| All four calibration/development switching endpoints | **0** |

### Original R26 factorial comparison

The independently obtained discrepancies agree with the reported precision limits.

| R26 reference field | Maximum absolute difference |
|---|---:|
| nats1 | 6.16083e−11 |
| nats2 | 1.08402e−10 |
| nats3 | 7.85647e−11 |
| \(\kappa_3\) | 1.91298e−10 |
| \(V_{\rm AAA}\) | 3.77148e−11 |
| Global/tiered Full − Six | 3.71184e−12 |
| Global/tiered Full − Static | 1.27084e−11 |

These are consistent with R26's ten-significant-digit utility exports.

The 1,080 directly comparable factorial and uncoded-INT8 beta records agree with calibration NLL reconstructed from utilities to \(9.03\times10^{-11}\). All 1,280 beta records satisfy their fitted bounds.

Top-1 accuracy remains source-derived. The five-seed accuracy aggregates agree with their individual-seed means to \(1.11\times10^{-16}\). Independent reconstruction from class logits is unavailable.

## 3. Methodological stress checks

### 3.1 Calibration and development isolation — PASS

| Function | Audit finding |
|---|---|
| `build_per_subset_receiver`, L750–776 | Ranks receivers exclusively by calibration raw nats. Applies the frozen selection to both splits. |
| `choose_best_pair_on_cal`, L779–804 | Uses calibration utilities exclusively. |
| `fast_exact_rates`, L206–243 | Uses calibration action differences and channel probabilities. |
| `evaluate_policy_cell`, L565–581 | Static, Six, Full and Shuffled are calibration-frozen. Oracle and BestFixedDev intentionally use development information. |

R26 uses disjoint modulo-three gallery, calibration and development poses. Beta fitting and INT8 quantization bounds use calibration data.

**Qualification:** the same 100 physical objects occur in both splits. R26 additionally used a development probe to adjust the L1 degradation condition, at L785–865. R43 therefore supports a development-study conclusion conditional on the inherited design. It does not establish independent-object confirmation.

### 3.2 The stronger receiver does lose on development data

The proposition that calibration-selected `strong_rx_fa_cp` always weakly dominates both pure receivers on development data is **false**.

| Codec | Level | Calibration | Losing subsets | Superior receiver | Dev loss, nat |
|---|---|---|---|---|---:|
| FP32 | L2 | Both | 001, 010, 100 | CP | 0.0017756373 |
| INT8 | L2 | Both | 001, 010, 100 | CP | 0.0018096511 |
| FP32 | L3 | subset_beta | 011, 110 | CP | 0.0059842049 |

Overall, **14/112 pooled subset decisions** lose to CP. None lose to FA.

Under individual-seed selection, **24/560** lose, including 20 to CP and four to FA. The largest loss is 0.01035598 nat.

At L2, the selected receiver also produces lower total Full utility than pure CP in all eight tiered codec/mode/pair combinations.

**Mandatory terminology:** describe this as a calibration-selected receiver. Universal development dominance is unsupported.

### 3.3 Four-action comparison — PASS under the stated information model

The wide pair `101` wins on calibration and development across all 56 pooled configurations and all 280 individual-seed configurations.

The minimum development expected-AAB advantage over the best adjacent pair is:

- Pooled — **0.0026232771 nat**
- Individual seed — **0.0019197978 nat**

Therefore, allowing posterior-dependent selection among all four actions produces **zero incremental expected utility** over `{AAA, AAB_101}` under the registered history-only decision model.

This equivalence depends on the available information. For example, 43/100 objects favor `110` over `101` individually at FP32 L3 subset-beta. The aggregate dominance result cannot be extended to an object-conditioned or current-arrival-aware transmitter.

### 3.4 Bootstrap and the L3 knife-edge flip

The reported calibration differences are genuine.

| Codec | Calibration FA−CP, 011/110 | Development FA−CP | Pooled mask |
|---|---:|---:|---|
| FP32 | +0.000068119372474 | −0.005984204904 | `FFFFCFC` |
| INT8 | −0.000014883734284 | −0.006143824808 | `FFCFCCC` |

Both codecs independently produce exactly the same five seed-specific patterns: two FA-adjacent selections and three CP-adjacent selections.

I reproduced the original 10,000-draw PCG64 object bootstrap. All draws have positive singleton denominators.

#### Alternative bootstrap estimands

L3 subset-beta, adjacent pair, \(w=0.23\). All entries are 95% percentile intervals in nats.

| Bootstrap procedure | FP32 | INT8 |
|---|---|---|
| Published frozen Full − Static | [−0.000484, 0.026098] | [0.003255, 0.023757] |
| Frozen Full − resampled BestFixedDev | [−0.000484, 0.018874] | [0.003255, 0.019404] |
| Reselect receiver, keep policy rates and Static frozen | [0.003381, 0.026059] | [0.003424, 0.026090] |
| Reselect receiver and Full, retain original Static | [0.003888, 0.026900] | [0.003912, 0.026926] |
| Reselect receiver, Full and calibration Static | [0.003888, 0.019202] | [0.003912, 0.019199] |

These sensitivities use paired resampling of calibration and development object IDs, retaining the R26 fitted betas.

The adjacent CP selection frequency under resampling is **50.39% FP32** and **50.55% INT8**. The selector is extremely unstable.

Forcing the same receiver mask provides a direct diagnostic.

| Forced mask | FP32 Full−Static | INT8 Full−Static |
|---|---:|---:|
| `FFFFCFC` | 0.01310931 | 0.01313010 |
| `FFCFCCC` | 0.01366171 | 0.01369724 |

**Finding:** the published bootstrap correctly estimates the conditional performance of its frozen policies. There is no implementation error in its Static versus BestFixedDev handling. Its intervals exclude receiver-selection and beta-fitting uncertainty.

The paired INT8-minus-FP32 gain intervals are:

- Adjacent — **[−0.005464, +0.006593] nat**
- Wide — **[−0.001960, +0.002250] nat**

Neither establishes a codec advantage. The different zero-crossing behavior of the separately reported intervals does not establish significant codec superiority.

### 3.5 Mechanism percentages require inferential qualification

The reported point-estimate changes generally reproduce. Paired confidence intervals for the changes themselves reveal weaker evidence.

| Comparison of Full−Static increments | Change, nat | Paired 95% CI |
|---|---:|---:|
| M1, strong versus FA, adjacent | −0.006676 | [−0.014737, +0.001368] |
| L3, strong versus FA, adjacent | +0.003405 | [−0.013020, +0.019139] |
| M1, wide versus adjacent, strong | +0.001505 | [−0.004972, +0.008326] |
| L3, wide versus adjacent, strong | −0.002371 | [−0.019654, +0.015661] |
| L2, wide versus adjacent, strong | +0.006100 | [−0.000200, +0.013366] |

All five intervals include zero. Report the amplification and shrinkage percentages as descriptive effects.

The hundreds of intervals are pointwise, with shared objects and repeated conditions. There is no simultaneous coverage or multiplicity correction.

## 4. Mathematical and theoretical audit

### 4.1 Valid identities

For matched first and second arrival moments, inclusion–exclusion gives

\[
P_H(S)-P_L(S)=(-1)^{3-|S|}\delta.
\]

The additive AAB action has vanishing third finite difference. Consequently,

\[
K(f)=K(u),\qquad
\Delta_H-\Delta_L=\delta K.
\]

Both hold without singleton symmetry.

The equal-prior gross-gain theorem is correct **relative to the development-optimal fixed action**.

\[
G=
\begin{cases}
0,&\Delta_L\Delta_H\geq0,\\
\min(\pi_L|\Delta_L|,\pi_H|\Delta_H|),&\text{otherwise}.
\end{cases}
\]

The equality case includes ties. A calibration-frozen Static action can be suboptimal on development data, in which case Oracle−Static can exceed this ceiling.

### 4.2 Mandatory correction to the peak theorem

**REPORT L168–169 incorrectly asserts a unique midpoint optimum for general priors.**

For a common nonzero slope \(s\), with environment-labeled roots \(w_L,w_H\),

\[
\boxed{w^*=\pi_Lw_L+\pi_Hw_H}
\]

and

\[
\boxed{\max_w G=\pi_L\pi_H|\delta K|}.
\]

The arithmetic midpoint occurs for equal priors. The unrestricted optimum also requires that \(w^*\) be feasible. If \(K=0\), \(\delta=0\), or either prior is zero, the peak is zero and uniqueness fails.

I numerically verified the corrected peak identity across all 336 cells, both splits and six prior settings, with maximum error \(2.02\times10^{-16}\).

### 4.3 Missing assumptions for interval width and pair translation

In general,

\[
s_p=P(\mathrm{aux}_p\text{ arrives})u(\{\mathrm{aux}_p\}),
\qquad
W_p=\frac{|\delta K|}{|s_p|},
\]

assuming zero empty-set utility.

The report's simplification

\[
W=\frac{|K|}{8u_1}=\frac{|\kappa_3|}{8}
\]

requires positive equal singleton utilities and the specified 0.5 arrival marginals.

The pair-translation formula additionally requires the common 0.375 pair-arrival probabilities and identical auxiliary utility.

All these assumptions hold in the present data. The maximum singleton spread is **exactly zero**, including individual objects. The numerical pair-translation error is \(1.11\times10^{-16}\).

Without these assumptions, the width can depend on the chosen pair, and pair preference can depend on \(w\). For zero slope, the switching-root formula is undefined.

### 4.4 Midpoint tie-handling defect

This is a genuine numerical issue in `diag_cal_mid`.

Exact posterior ties carry:

- Full — **1.6950643%** probability mass
- Six — **3.2981745%** probability mass

At the calibration midpoint, Static is mathematically tied. Floating-point evaluation selects AAA in 49/112 cells and AAB in 63/112 cells.

Applying a consistent AAA-on-tie rule changes:

| Quantity | Maximum absolute change |
|---|---:|
| Full − Static | 0.0015783224 nat |
| Full − BestFixedDev | 0.0000272149 nat |
| Full − Six | 0.0000257385 nat |
| Full − Static CI endpoint | 0.0072730655 nat |
| Shuffle removal | 4.117033 percentage points |

The Full utility changes in 66/112 midpoint cells. The 224 operational rows are unaffected.

**Mandatory fix:** explicitly resolve analytical midpoint ties and equal-likelihood history classes using a deterministic rule. Regenerate the diagnostic rows.

### 4.5 Finite-sample calibration mismatch

The frozen main grid passes its reported sign checks. The larger sweep exposes exceptions:

- **9/4,800** calibration/development interval-membership disagreements.
- **12/4,800** optimal fixed-action disagreements.
- **5/4,800** negative Full−Static increments.
- **5/4,800** negative Full−Six increments.

A direct counterexample to L181 occurs at FP32 L3 subset-beta strong receiver, wide pair, \(w=0.26\).

\[
w_H^{cal}=0.25954219,\qquad w_H^{dev}=0.26030712.
\]

The frozen Full gain is zero, while development Oracle−BestFixedDev is **+0.000146505 nat**.

The calibration interval predicts the calibration-optimal policy's switching behavior. It does not guarantee development Oracle behavior.

## 5. Deployment observability

R26 L381–468 supports the principal receiver distinctions.

| Receiver | Audit |
|---|---|
| FA | Normalized class-mean prototypes, 307,200 FP32 bytes. Permutation-invariant fusion. |
| Independent pose | 7,372,800 FP32 gallery bytes. Independent pose minimization followed by averaging. |
| Common pose | Same gallery size. Joint minimization with registered relative shifts. |
| Strong receiver | Both receiver functions and a frozen seven-entry binary routing table. |

The independent `rev60` diagnostic comparison gives normalized \(V_{\rm AAA}\) losses of **0.00240841–0.00360181**, consistent with L70.

Required qualifications:

1. Common-pose fusion requires the relative alignment of received views. A singleton does not require camera orientation. Absolute pose is unnecessary.
2. The AAB protocol still requires identification of primary versus auxiliary task packets, including with permutation-invariant fusion.
3. Seven routing bits describe offline selection storage. Zero additional routing feedback does not imply zero communication overhead for history-dependent adaptation.
4. INT8 uses 768 payload bytes/view and **6,144 bytes of static FP32 quantization bounds**. The advertised 4× reduction applies to payload.
5. FP32 denotes serialized feature precision. R26 performs DINO inference with BF16 autocasting and receiver scoring in float64.

## 6. Line-by-line REPORT.md amendments

### 6.1 Mandatory numerical replacements — L47–62

The following are the correct `Acc2 (%) / nats2 / nats3` values at the report's displayed precision. Across these columns, **43 entries require correction**.

| Report line | Correct Acc2 | Correct nats2 | Correct nats3 |
|---:|---:|---:|---:|
| 47 | 74.5 | 3.804 | 3.868 |
| 48 | 76.8 | 3.863 | 3.913 |
| 49 | 74.5 | 3.806 | 3.871 |
| 50 | 76.8 | 3.880 | 3.936 |
| 51 | 66.0 | 3.439 | 3.536 |
| 52 | 68.4 | 3.479 | 3.558 |
| 53 | 66.0 | 3.444 | 3.541 |
| 54 | 68.4 | 3.518 | 3.613 |
| 55 | 40.0 | 2.229 | 2.352 |
| 56 | 42.1 | 2.148 | 2.260 |
| 57 | 40.0 | 2.237 | 2.367 |
| 58 | 42.1 | 2.258 | 2.441 |
| 59 | 18.7 | 1.142 | 1.211 |
| 60 | 20.1 | 1.006 | 1.068 |
| 61 | 18.7 | 1.151 | 1.230 |
| 62 | 20.1 | 1.135 | 1.294 |

The remaining numerical columns in this table pass. The errors exceed rounding tolerance.

### 6.2 Other reporting discrepancies

| Lines | Required amendment |
|---|---|
| 4–5 | Distinguish source inspection and recorded resource measurements from independently logged historical access. |
| 20–21 | Qualify the equal-prior, symmetric-singleton assumptions. Mixed and INT8 Top-1 fields are absent from the main CSV. |
| 30–39 | Numerical claims pass. Clarify that 16,000 of 28,000 codec utility rows belong to the two selected codecs. |
| 43 | R26 aggregate accuracy does not permit reconstruction of mixed-receiver per-mask accuracy. |
| 68–71 | Apply deployment qualifications above. |
| 73 | The quoted 0.189, 0.219, 0.0646 and 0.0671 are calibration differences. Development counterparts are **0.18630, 0.21994, 0.06388 and 0.07399**. The proposed winner's-curse explanation is untested causally. |
| 83 | Pooled \(w_H\le0.227\) passes. Individual-seed calibration maximum is **0.22806088**. All zero-gain assertions at 0.23 remain correct. |
| 87–103, 111–121 | **Every displayed numerical value and CI passes.** These are selected comparisons. Several pure-CP and other controls are omitted, making “complete comparison” inaccurate. |
| 126–134 | Percentage calculations pass. Qualify amplification and shrinkage using the paired uncertainty results above. Changing pairs does not eliminate all cross-receiver variance. |
| 135 | The all-four L1 selection result holds for pooled selection. Individually, `indep_pose` wins on `111` in only 3/5 seeds per mode. |
| 141–146 | **Every displayed number and CI passes.** |
| 148 | The wide-pair gain changes by **+0.000151447 nat**. Claiming no effect is incorrect. The \(10^{-4}\) bound needs restriction to operational Full−Static rows outside the L3 exception. |
| 154–162 | Stored residual maxima reproduce. The reported \(8.88\times10^{-16}\) is the AAB finite-difference residual. Direct \(|K(f)-K(u)|\) reaches \(1.33227\times10^{-15}\). |
| 164–171 | Correct the general-prior optimum, comparator and degeneracy assumptions as above. |
| 172 | Oracle decline is **79.3451%**, rounding to **79.3%**. Recorded midpoint efficiency across all rows ranges **75.204%–81.464%**, and FP32 alone **76.350%–81.464%**. Exact matched-midpoint efficiency is \(2A_{\rm Full}-1=81.46428\%\). |
| 176 | Sign agreement is indeed **336/336**. Actual action directions consist of **260 opposite-sign**, **56 both AAB**, and **20 both AAA** cells. Positive \(K\) establishes ordering, not universal opposite signs. |
| 177–179 | Both **224/224** claims pass for the operational grid. |
| 181 | False as a universal development prediction. See the \(w=0.26\) counterexample. |
| 182 | The 0.02 boundary heuristic has counterexamples. FP32 L3 fixed-beta strong wide has edge distance 0.019057 and strictly positive CI. |
| 183 | Unequal priors alone do not force strict loss relative to the prior-adjusted Oracle ceiling. Excess signaling cost gives negative net utility unless opting out is permitted. |
| 189–193 | External pre-registration and weight-selection qualifications below are mandatory. |
| 199–204 | All four row counts pass. Include the report itself in the integrity manifest. |

## 7. External primary weight and cherry-picking audit

**Independent pre-registration status — UNVERIFIED.**

The audited R43 directory is untracked at inspected HEAD `d1c22718f`. I found no corresponding committed pre-results weight lock. The sweep file predates `REPORT.md` by approximately 4 minutes 41 seconds. The R43 script does not register \(w_{\rm primary}=0.20\) before evaluating the sweep.

### Exact COIL behavior at \(w=0.20\)

Strong FA/CP receiver, subset-beta, optimized pair `101`.

| Level | FP32 Full−Static | FP32 Full−Six | FP32 Oracle ceiling | INT8 Full−Static |
|---|---:|---:|---:|---:|
| L1 | 0.001507233 | 0.001024830 | 0.003744926 | 0.001500433 |
| L2 | 0.009144834 | 0.004881706 | 0.014142183 | 0.009130282 |
| L3 | 0.011289681 | 0.004755640 | 0.015057656 | 0.010836590 |
| M1 | **0** | **0** | **0** | **0** |

The FP32 intervals quoted in L193 are correct.

My additional frozen-policy bootstrap at \(w=0.20\) gives FP32 Full−Static intervals of:

- L1 — [−0.002510, +0.005159]
- L2 — [+0.002985, +0.015098]
- L3 — [+0.002316, +0.019928]
- M1 — [0, 0]

### Selection-bias finding

| Weight | Positive Full−Static cells across 96 configurations |
|---:|---:|
| 0.15 | 48 |
| 0.18 | 72 |
| 0.19 | 76 |
| **0.20** | **80** |
| 0.21 | 56 |
| 0.25 | 40 |

**0.20 uniquely maximizes positive-effect coverage across the entire 50-weight sweep.** It also uniquely maximizes coverage among the 32 strong-receiver configurations, with 28 positive cells.

Conversely, the four-level mean FP32 strong subset-beta wide-pair gain peaks at 0.15, with 0.014316526 nat versus 0.005485437 nat at 0.20.

Thus 0.20 is not the mean-gain optimum, but it is favorable under another natural selection criterion. This coincidence does not prove intentional cherry-picking. It prevents certification of a COIL-independent choice.

The 5:1 preference is a defensible modeling assumption. Calling it an established deployment standard requires separate evidence.

**Mandatory amendment:** designate the three weights as COIL-informed prospective external evaluation settings, and independently commit their specification before external evaluation. Preserve all three outcomes and the predicted external switching intervals.

---

## Final disposition

**`PASS_WITH_AMENDMENTS`**

The independently reconstructed operational CSV results, frozen-policy bootstrap, equal-prior \(K\) theory and history-only pair-dominance result survive forensic scrutiny.

Acceptance of the report requires correction of the 43 numerical transcription errors, deterministic midpoint tie handling, the general-prior theorem, selection-uncertainty disclosures, calibration-transfer caveats and external weight provenance.

No locked holdout was opened by this audit. No worktree file was modified.