# R22-AUDIT — Independent forensic audit

**Cycle 6 · Round 22 · Blind-6 · `R22-EXP-P1-PILOT`**

## 1. Executive verdict

| Decision | Verdict |
|---|---|
| Protocol-literal pilot result | **UPHOLD PASS** |
| Independent raw-image reproduction | **PASS** |
| CSV and JSON numerical integrity | **PASS** |
| Causal-history enumeration | **PASS** |
| Calibration and evaluation separation | **PASS** |
| Evidence for a specifically multiview higher-order advantage | **NOT ESTABLISHED** |
| Evidence for higher-order delivery-sensitive allocation | **ESTABLISHED under the specified contract** |
| Locked confirmation holdouts | **KEEP ALL 18 SEALED** |
| Automatic advancement to confirmation | **NO** |

The pilot is numerically sound. Its principal scientific limitation is **near-complete single-view recognition saturation**.

The independent stress test exposes a more interesting result than the original pilot:

> Distinct views substantially improve perception and total expected task utility while generally reducing the incremental decision value of higher-order delivery information. Under sufficiently severe degradation, common-pose fusion can even produce negative third-order interaction and destroy the robust allocation reversal.

The three-copy repetition control remains an exceptionally strong baseline for the higher-order effect.

### Audit execution record

- Used the specified frozen Python runtime and CPU-only environment.
- Independently implemented all forensic calculations.
- Did not import or execute `run_r22_p1_pilot.py`.
- Used in-memory Python execution with bytecode generation disabled.
- Executed no Git commands.
- Created, modified and deleted **zero files**.
- Opened **zero locked holdouts**.
- Measured approximately **121.77 aggregate CPU-seconds** for the stress-test runs, including the independent repeat and additional severe-noise diagnostics. This is below the 180 CPU-second limit.

---

# 2. Independent artifact and numerical audit

## 2.1 Artifact completeness

I inspected the pilot implementation, report, complete JSON summary, all three CSV tables, CPU ledger, review contract, development manifest and raw ZIP archive.

| Artifact | Data rows | Columns | Integrity |
|---|---:|---:|---|
| `per_object_subset_utilities.csv` | 12,800 | 10 | PASS |
| `w_grid_reversals.csv` | 1,600 | 33 | PASS |
| `causal_history_table.csv` | 52,800 | 17 | PASS |
| `cpu_charge.jsonl` | 12 | — | PASS |

The object table contains all combinations of two primary receiver families, four spacings, two splits, 100 objects and eight masks. The secondary receiver utilities are preserved in additional columns.

The causal table contains all 16 receiver–spacing configurations, 100 weights, three history lengths and 11 controllers.

All three CSV SHA-256 digests match both the current JSON summary and the recorded initial-run digests.

| CSV | Verified SHA-256 |
|---|---|
| Per-object utilities | `639ebfe2018e09eff082a019858ce9af784180a105485f28360c446b77d06597` |
| Weight grid | `bfa8706dcd12b1566bf68aeb190ad0289eb7f2d7438adff3f9117de42cc02b26` |
| Causal history | `13e6056186c10b2c0c5220c007f8b0995d982e07376f0e8cf0958a5290aac33a` |

The current pilot script also matches its recorded SHA-256.

## 2.2 Exact CSV recomputation

I independently reconstructed the split-specific normalizations, subset interactions, expected allocation utilities, bootstrap intervals, sign support, qualifying weights, controller values and threshold decisions.

### Numerical discrepancies

| Verification | `max_abs_diff` |
|---|---:|
| CSV grid rows against embedded JSON rows | **0.0** |
| CSV causal rows against embedded JSON rows | **0.0** |
| Per-object CSV normalized utilities | **0.0** |
| Per-object CSV aggregates against JSON utility summaries | **0.0** |
| Raw causal CSV aggregates against JSON history summaries | **0.0** |
| Independently recomputed grid action values and margins | `3.3306690738754696e-16` |
| Independently recomputed reversal interval statistics | `1.1102230246251565e-16` |
| Independently recomputed bootstrap κ₃ confidence limits | `2.6645352591003757e-15` |
| Bootstrap action-difference confidence limits | `3.3306690738754696e-16` |
| Bootstrap sign supports | **0.0** |
| Independently recomputed controller expected utilities, all rows | `1.3322676295501878e-14` |
| Full − Six, all applicable rows | `6.661338147750939e-15` |
| Full − Static, all applicable rows | `1.3211653993039363e-14` |
| Conditional-shuffle removal fraction | `2.9404745305328106e-10` |
| Qualification and threshold booleans | **0.0** |

The larger discrepancy in the shuffle fraction comes from division by very small incremental gains, particularly at short history lengths. The underlying expected utility discrepancies remain at floating-point accumulation precision.

I also parsed the numerical tables in `PILOT_REPORT.md` and checked their displayed rounding.

| Markdown section | Maximum discrepancy before display rounding |
|---|---:|
| Recognition and allocation | `4.999295971530593e-06` |
| Classification percentages, percentage points | `4.5312499992178346e-06` |
| H=16 controller ranges | `4.846540536049271e-07` |
| Illustrative controller utilities | `4.985654379341398e-07` |
| CPU ledger | `4.961100518841022e-05` |

**Every checked displayed value rounds correctly.**

## 2.3 Raw archive and split integrity

Verified archive SHA-256:

```text
fcb4b8b01c0778f416d8d7a09f45082c4f7075cc74743dcddd5c44307bd4afe7
```

The archive matches the development manifest and pilot summary.

| Property | Independent result |
|---|---:|
| Object identities | 100 |
| Poses per identity | 72 |
| Complete unique image grid | 7,200 |
| Original image dimensions | 128 × 128 RGB |
| Gallery images | 2,400 |
| Calibration images | 2,400 |
| Development evaluation images | 2,400 |
| Feature dimension | 768 |
| Split intersections | 0 |
| Locked confirmation holdouts opened during audit | **0/18** |

The independent decoder directly read the PNGs from the ZIP into memory, used Pillow bilinear resizing to 16 × 16 RGB, and scaled the resulting float64 features by 255.

The pose shifts are 6, 12 and 24 indices. Each is divisible by three, so constructing the three-view tuples preserves the modulo-three split exactly.

**Leakage finding:** I found no calibration/development overlap, evaluation-driven temperature fitting, future-mask access or evaluation-driven deployable policy selection. The explicitly labeled development oracle is correctly isolated.

The pilot's source and recorded metadata support the claimed zero holdout use. Historical filesystem access outside the inspected implementation cannot be independently reconstructed from these artifacts alone.

---

# 3. S1 — Independent channel and witness reconstruction

I constructed the two exchangeable channel distributions from their specified mixture probabilities using exact rational arithmetic.

## 3.1 Eight-mask probability laws

| Delivery mask | Env L | Env H |
|---|---:|---:|
| 000 | 0.34375 | 0.28125 |
| 001 | 0.03125 | 0.09375 |
| 010 | 0.03125 | 0.09375 |
| 011 | 0.09375 | 0.03125 |
| 100 | 0.03125 | 0.09375 |
| 101 | 0.09375 | 0.03125 |
| 110 | 0.09375 | 0.03125 |
| 111 | 0.28125 | 0.34375 |

| Moment | Env L | Env H |
|---|---:|---:|
| \(P(S_1)\) | 0.5 | 0.5 |
| \(P(S_2)\) | 0.5 | 0.5 |
| \(P(S_3)\) | 0.5 | 0.5 |
| \(P(S_1S_2)\) | 0.375 | 0.375 |
| \(P(S_1S_3)\) | 0.375 | 0.375 |
| \(P(S_2S_3)\) | 0.375 | 0.375 |
| \(P(S_1S_2S_3)\) | 0.28125 | 0.34375 |

**Channel `max_abs_diff` against JSON = 0.0.**

## 3.2 Analytical witness

For the original witness \(f(n)=1-0.2^n\), independently evaluated allocation utilities are:

| Allocation | Env L | Env H |
|---|---:|---:|
| BBB | 0.1248 | 0.1312 |
| ABB | 0.5120 | 0.5120 |
| AAB | **0.6400** | 0.6400 |
| AAA | 0.6240 | **0.6560** |

The third A acquisition contributes 0.064 in L and 0.096 in H. The alternative B acquisition contributes 0.080 in both.

**Witness `max_abs_diff` against JSON = 0.0.**

**S1 verdict — PASS.**

---

# 4. S2 — Independent pixel-level reconstruction

## 4.1 Clean-room implementation

The independent implementation constructed the nearest-template class scores from squared Euclidean distances, minimized over the common cyclic gallery pose, and fitted inverse temperatures using the calibration split.

For late fusion, it independently averaged the calibrated single-view class probabilities.

The calibration stage was completed before evaluation decoding in the independent clean reconstruction.

### Raw-image reproduction errors

| Quantity | `max_abs_diff` against pilot artifacts |
|---|---:|
| Strict top-1 counts | **0.0** |
| Finite inverse temperatures | `3.064215547965432e-14` |
| Shared inverse temperatures | `3.8191672047105385e-14` |
| Common-pose per-object subset utility | `3.8191672047105385e-14` |
| Late-probability per-object subset utility | `3.8191672047105385e-14` |
| Common/late mean single-view utility | `8.881784197001252e-16` |
| Common/late eight-mask mean utilities | `1.7763568394002505e-15` |
| Common/late normalized utility vectors | `2.220446049250313e-16` |
| Common/late κ₃ | `4.440892098500626e-16` |
| Common/late expected L/H utilities | `2.220446049250313e-16` |
| Shared-temperature sensitivity summaries | `8.881784197001252e-16` |

I additionally reconstructed the log-opinion-pool and product-of-experts receiver outputs. Their maximum per-object discrepancies were \(3.82\times10^{-14}\) and \(1.15\times10^{-13}\), respectively.

## 4.2 Independently recovered clean subset utilities

Utilities below are development NLL reductions in nats.

The circular symmetry makes masks `001`, `010` and `100` identical in aggregate. Masks `011` and `110` likewise have identical aggregate utilities.

| Receiver | Spacing | Single | 011 / 110 | 101 | 111 | κ₃ |
|---|---:|---:|---:|---:|---:|---:|
| Common | 30° | 4.602211 | 4.605170 | 4.605170 | 4.605170 | 0.9987140 |
| Common | 60° | 4.602211 | 4.605170 | 4.605170 | 4.605170 | 0.9987140 |
| Common | 120° | 4.602211 | 4.605170 | 4.605170 | 4.605170 | 0.9987140 |
| Common | 0° | 4.602211 | 4.602211 | 4.602211 | 4.602211 | 1.0000000 |
| Late | 30° | 4.602211 | 4.602347 | 4.602422 | 4.602418 | 0.9999402 |
| Late | 60° | 4.602211 | 4.602422 | 4.602483 | 4.602507 | 0.9999136 |
| Late | 120° | 4.602211 | 4.602483 | 4.602483 | 4.602556 | 0.9998974 |
| Late | 0° | 4.602211 | 4.602211 | 4.602211 | 4.602211 | 1.0000000 |

The empty-subset utility is exactly zero.

The maximum independently verified eight-mask identity error from the CSV utilities is:

\[
\boxed{2.0816681711721685\times10^{-16}}
\]

This is comfortably below the \(10^{-8}\) requirement.

## 4.3 Calibration and evaluation interactions

| Receiver | Spacing | κ₃ calibration | κ₃ development |
|---|---:|---:|---:|
| Common | 30° | 0.996736725 | 0.998713994 |
| Common | 60° | 0.996736725 | 0.998713994 |
| Common | 120° | 0.996736725 | 0.998713994 |
| Common | 0° | 1.000000000 | 1.000000000 |
| Late | 30° | 0.998562189 | 0.999940226 |
| Late | 60° | 0.998533373 | 0.999913622 |
| Late | 120° | 0.998516905 | 0.999897382 |
| Late | 0° | 1.000000000 | 1.000000000 |

**S2 verdict — PASS under the registered criterion.**

The scientific construct being measured requires considerably more scrutiny.

---

# 5. The saturation and zero-temperature confounder

## 5.1 Strict top-1 counts

Independent reconstruction confirms the stored `strict_top1_counts`.

| Split | Spacing | Each single mask | Each pair mask | Triple |
|---|---|---:|---:|---:|
| Calibration | 30°, 60°, 120° | 2398/2400 | 2400/2400 | 2400/2400 |
| Development | 30°, 60°, 120° | 2399/2400 | 2400/2400 | 2400/2400 |
| Calibration | 0° duplicate | 2398/2400 | 2398/2400 | 2398/2400 |
| Development | 0° duplicate | 2399/2400 | 2399/2400 | 2399/2400 |

The development single-view accuracy is therefore

\[
\frac{2399}{2400}=99.9583333\%.
\]

Only **one development query out of 2,400** has an incorrect single-view prediction.

The maximum possible NLL reduction is

\[
\log 100=4.605170185988092.
\]

The observed single-view reduction is

\[
4.602210951142186.
\]

The remaining headroom is approximately **0.002959235 nats**, or **0.0643%** of the available information.

This evaluation makes complementary visual information exceptionally difficult to distinguish from redundant packet delivery.

## 5.2 Is \(\beta=+\infty\) an implementation error?

**No. It is a mathematically valid boundary solution.**

For scores \(s_{ic}\), the calibration objective is

\[
\mathcal L(\beta)=
\frac1N\sum_i
\left[
\log\sum_c e^{\beta s_{ic}}
-\beta s_{iy_i}
\right].
\]

Its derivative is

\[
\mathcal L'(\beta)=
\frac1N\sum_i
\left[
\sum_c p_\beta(c|i)s_{ic}-s_{iy_i}
\right].
\]

If the correct class is strictly maximal for every calibration example, this derivative remains negative at every finite inverse temperature.

The infimum is approached as \(\beta\to+\infty\).

| Spacing | β single | β pair | β triple |
|---|---:|---:|---:|
| 30° | 2.1163151113 | +∞ | +∞ |
| 60° | 2.1163151113 | +∞ | +∞ |
| 120° | 2.1163151113 | +∞ | +∞ |
| 0° | 2.1163151113 | 1.0581575557 | 0.7054383704 |

The initial run's very large finite inverse temperatures arose from floating-point saturation. The verification run correctly represented the limiting distribution.

All relevant development examples also have the correct unique maximum. Consequently, the boundary solution assigns probability one to the correct class and yields the maximum possible utility for every distinct-view pair and triple.

**Scientific concern:** A single incorrect development prediction under such a boundary fit could produce infinite NLL. The clean pilot happens to avoid this failure.

The finite shared-temperature sensitivity check also reproduces:

| Spacing | Shared-temperature κ₃ |
|---|---:|
| 30° | 0.999135 |
| 60° | 0.998885 |
| 120° | 0.998715 |

Thus the large interaction survives finite shared temperatures. Recognition saturation remains the dominant explanation.

## 5.3 Exact duplicated-view equivalence

For an exact duplicated view with consistent calibration, every nonempty received subset supplies the same normalized utility:

\[
\tilde U(S)=
\begin{cases}
0,& S=\varnothing,\\
1,& S\ne\varnothing.
\end{cases}
\]

Its third finite difference is

\[
\kappa_3=1-3+3-0=1.
\]

The expected utility reduces identically to one-of-three packet survival:

\[
V_e(AAA)=1-P_e(000).
\]

Therefore,

\[
V_L(AAA)=1-0.34375=0.65625,
\]

\[
V_H(AAA)=1-0.28125=0.71875.
\]

And

\[
V_H(AAA)-V_L(AAA)=0.0625.
\]

For AAB, the two repeated A packets succeed at least once with probability

\[
P(S_1\cup S_2)=0.5+0.5-0.375=0.625.
\]

The B packet contributes \(0.5w\).

Thus

\[
D_L(w)=0.03125-0.5w,
\qquad
D_H(w)=0.09375-0.5w.
\]

The continuous sign reversal interval is

\[
0.0625<w<0.1875.
\]

Imposing the registered minimum action margin of 0.002 gives

\[
0.0665\le w\le0.1835.
\]

On the registered grid this is exactly

\[
\boxed{w\in[0.07,0.18]}.
\]

**The complete pilot reversal interval can therefore be derived without any multiview visual complementarity.**

A qualification matters here. Exact duplication gives \(\kappa_3=1\) for the calibrated common-pose and arithmetic-probability receivers because repeated evidence leaves their predictions unchanged. Arbitrary fusion rules can violate this idempotence. The pilot's product-of-experts duplicate control illustrates that exception.

## 5.4 Did complementary views add to κ₃?

The clean common-pose normalized utilities are

\[
\tilde U_1=1,\qquad
\tilde U_2=\tilde U_3=1.0006430028691242.
\]

Consequently,

\[
\begin{aligned}
\kappa_3
&=1.0006430028691242\\
&\quad-3(1.0006430028691242)+3\\
&=0.9987139942617516.
\end{aligned}
\]

Relative to exact duplication:

\[
\boxed{
\Delta\kappa_3
=-0.0012860057382484
}
\]

**The distinct visual views subtract approximately 0.00129 from the interaction.**

| Quantity | Exact repetition | Distinct common-pose views |
|---|---:|---:|
| κ₃ | 1.000000000 | 0.998713994 |
| \(V_L(AAA)\) | 0.656250000 | 0.656611689 |
| \(V_H(AAA)\) | 0.718750000 | 0.719031314 |
| Equal-prior AAA utility | 0.687500000 | **0.687821501** |
| H−L displacement | **0.062500000** | 0.062419625 |

The additional visual information improves overall utility while slightly reducing the channel-dependent displacement.

That distinction is fundamental to interpreting the pilot.

---

# 6. S3–S5 — Reversal and causal-history audit

## 6.1 Allocation reversal and bootstrap

I independently generated 1,000 paired object bootstrap samples with seed 2206. Each resampled population was renormalized using its own single-view utility.

| Receiver | Spacing | Development κ₃ | 95% bootstrap CI | Robust interval | Minimum margin |
|---|---|---:|---|---|---:|
| Common | 30° | 0.998714 | [0.997236, 0.999689] | [0.07, 0.18] | 0.003629 |
| Common | 60° | 0.998714 | [0.997236, 0.999689] | [0.07, 0.18] | 0.003629 |
| Common | 120° | 0.998714 | [0.997236, 0.999689] | [0.07, 0.18] | 0.003629 |
| Common | 0° | 1.000000 | [1, 1] | [0.07, 0.18] | 0.003750 |
| Late | 30° | 0.999940 | [0.99986, 0.99999] | [0.07, 0.18] | 0.00374 |
| Late | 60° | 0.999914 | [0.99981, 0.99999] | [0.07, 0.18] | 0.00373 |
| Late | 120° | 0.999897 | [0.99977, 0.99999] | [0.07, 0.18] | 0.00373 |
| Late | 0° | 1.000000 | [1, 1] | [0.07, 0.18] | 0.003750 |

All 12 robust weights have **100% joint bootstrap support** for both action signs in the clean experiment.

The direction is AAB in L and AAA in H.

**S3 verdict — PASS.**

## 6.2 Independent exact multinomial enumeration

I independently enumerated histories using combinations with replacement of the eight delivery symbols. This differs from the pilot's stars-and-bars implementation.

For a history of length \(H\),

\[
q_e(n)=
\frac{H!}{\prod_m n_m!}
\prod_m P_e(m)^{n_m}.
\]

I then grouped full count vectors by the six empirical single and pair counts, summed regime-specific likelihoods within each group, and independently evaluated the equal-prior Bayes classifiers.

| H | Full count vectors | Six-count classes | Six-count Bayes | Full Bayes |
|---:|---:|---:|---:|---:|
| 4 | 330 | 329 | 74.0356445313% | 74.3652343750% |
| 8 | 6,435 | 6,105 | 78.4055608383% | 82.5058007438% |
| 16 | 245,157 | 194,769 | **78.1696528061%** | **90.7321394227%** |

Classification probability `max_abs_diff` against JSON:

\[
\boxed{1.1102230246251565\times10^{-16}}
\]

The H=16 classification gap is approximately **12.56249 percentage points**.

The reviewer's correction is essential. Equal population moments do not prevent empirical lower-order counts from containing substantial regime information.

## 6.3 Exact controller utilities at \(w=0.12\)

Primary common-pose receiver, 30°. The other two distinct primary spacings give identical results.

| Controller | H=4 | H=8 | H=16 |
|---|---:|---:|---:|
| Fixed AAA | 0.687821501 | 0.687821501 | 0.687821501 |
| Fixed AAB | 0.685241126 | 0.685241126 | 0.685241126 |
| Optimal static | 0.687821501 | 0.687821501 | 0.687821501 |
| Population moments | 0.687821501 | 0.687821501 | 0.687821501 |
| Six-count Bayes | 0.694198501 | 0.695492116 | 0.695403056 |
| **Full Bayes** | **0.694292329** | **0.696747458** | **0.699271126** |
| Direct empirical masks | 0.689194289 | 0.691248721 | 0.692959062 |
| Conditional shuffle | 0.694189465 | 0.695137166 | 0.693930472 |
| True-regime calibration policy | 0.702136220 | 0.702136220 | 0.702136220 |
| Development oracle | 0.702136220 | 0.702136220 | 0.702136220 |
| Independent-delivery control | 0.875321501 | 0.875321501 | 0.875321501 |

The independent-delivery control has a different delivery distribution. Its relevant comparison is its own zero adaptation gain.

The separate end-to-end reconstruction from raw ZIP pixels through exact historical allocation decisions, covering both primary receivers and all four spacings, yielded:

| Horizon | \(w=0.12\) controller utility `max_abs_diff` |
|---:|---:|
| 4 | `2.220446049250313e-16` |
| 8 | `2.220446049250313e-16` |
| 16 | `2.220446049250313e-16` |

## 6.4 Registered causal thresholds

At H=16 and \(w=0.12\):

| Test | Required | Reproduced | Verdict |
|---|---:|---:|---|
| Full − Six | ≥0.001 | 0.003868070854 | PASS |
| Full − Static | ≥0.002 | 0.011449624974 | PASS |
| Increment removed by shuffle | ≥80% | 138.070221% | PASS |
| Independent-delivery adaptation | 0 | 0 | PASS |

The conditional shuffle preserves the six empirical sufficient-statistic candidates and resamples the residual full-history information using the mixture-conditional distribution.

The removal fraction exceeds 100% because the shuffled policy falls below Six-count Bayes. This is mathematically permissible. It does not mean that more than all available causal information has been removed.

### Full clean H=16 comparison

| Receiver | Spacing | Maximum Full − Six | Maximum Full − Static | Passing weights |
|---|---:|---:|---:|---|
| Common | 30° | 0.003873437 | 0.011527828 | 0.08–0.17 |
| Common | 60° | 0.003873437 | 0.011527828 | 0.08–0.17 |
| Common | 120° | 0.003873437 | 0.011527828 | 0.08–0.17 |
| Common | 0° | **0.003875710** | 0.011505086 | 0.08–0.17 |
| Late | 30° | 0.003875793 | 0.011508975 | 0.08–0.17 |
| Late | 60° | 0.003875782 | 0.011510003 | 0.08–0.17 |
| Late | 120° | 0.003875716 | 0.011509766 | 0.08–0.17 |
| Late | 0° | 0.003875710 | 0.011505086 | 0.08–0.17 |

The tiny late-fusion maximum differences occur at the scale of grid alignment and calibration differences. They provide no meaningful evidence for a multiview-specific higher-order advantage.

The aggregate primary result is confirmed:

- 36 shared spacing–weight pairs tested.
- 30 pairs clear the causal thresholds.
- Ten shared weights pass, from 0.08 through 0.17.
- All required controller families are present.
- All four receiver variants reproduce the clean threshold decision.

**S4 verdict — PASS.**

**S5 verdict — PASS under the literal review contract.**

---

# 7. Compute, threading and provenance

## 7.1 CPU ledger

The complete ledger contains the original execution and analytic-boundary verification execution.

| Entry | Final cumulative charged seconds | Cap |
|---|---:|---:|
| First S1 | 5.063866 | 60 |
| First S2 | 14.261811 | 480 |
| First S3 | 14.291600 | 600 |
| First S4 | 15.093862 | 810 |
| First S5 | 18.197864 | 900 |
| First audit output | 18.894907 | 900 |
| Second S1 | 19.658645 | 60 |
| Second S2 | 28.476250 | 480 |
| Second S3 | 28.506509 | 600 |
| Second S4 | 29.288949 | 810 |
| Second S5 | 32.323197 | 900 |
| Second audit output | 33.534234 | 900 |

Independent totals:

| Quantity | Seconds |
|---|---:|
| Summed process CPU | 28.553067000 |
| Summed wall time | 33.534233933 |
| Summed conservative charges | 33.534233933 |
| Reported process charge including overhead | **33.537065635** |
| Authorized cap | 900.000000000 |

Every ledger row satisfies

\[
\text{charged}_i=\max(\text{CPU}_i,\text{wall}_i).
\]

The cumulative sums and embedded JSON ledger match exactly.

## 7.2 Runtime compliance

| Check | Result |
|---|---|
| Frozen Python 3.10.12 | PASS |
| NumPy 2.2.6 | PASS |
| SciPy 1.15.3 | PASS |
| Pillow 12.2.0 | PASS |
| Pilot-recorded OpenBLAS pools | 1 thread, 1 thread |
| Independently observed OpenBLAS pools | 1 thread, 1 thread |
| GPU visibility | Disabled |
| Recorded GPU consumption | 0.0 GPU-min |
| Audit GPU consumption | 0.0 GPU-min |

I found no evidence of parallel numerical execution or GPU use.

### Minor provenance limitations

The pilot's current script records its predecessor's digest and CSV digests. The supplied artifacts do not include the predecessor source itself for a full historical code comparison.

The final ledger measurement also precedes a very small final JSON append and Markdown write. This creates a negligible unmeasured tail. With more than 866 seconds of remaining pilot budget, it has no plausible effect on the authorization decision.

---

# 8. Independent non-saturated forensic stress test

## 8.1 Experimental design

All diagnostics used the same 100 unlocked identities and modulo-three splits.

### A. Sensor noise

The requested noise levels were evaluated exactly:

\[
\sigma\in\{0.15,0.30,0.50,0.75,1.00\}.
\]

I applied **unclipped**, additive, independent Gaussian noise to the resized 16 × 16 RGB float64 query features. Gallery templates remained clean.

- RNG was NumPy PCG64 with seed `2299`.
- Three independent noise realizations were generated per object and pose.
- Calibration and development noise arrays were independent.
- Standard-normal draws were matched across noise levels and spacings.
- Distinct physical poses receive independent noise within an acquisition tuple.
- The exact-duplicate control reuses the same noisy observation three times.
- The independent-repeat control uses three independently corrupted observations of the same underlying pose.
- Cyclic averaging of the three realizations preserves matched single-view marginal utilities.

**Important empirical correction:** The requested five noise levels produced single-view accuracies from 99.93% down to 70.51%. They did not reach approximately 25% with this feature representation and noise convention.

I therefore added two explicitly exploratory conditions, \(\sigma=1.85\) and \(2.00\), reaching 24.51% and 20.51% respectively. These additional conditions remain separate from the requested five-level grid.

### B. Sparse wide-baseline galleries

| Gallery | Retained pose indices | Templates per identity |
|---|---|---:|
| G4 | 0, 18, 36, 54 | 4 |
| G6 | 0, 12, 24, 36, 48, 60 | 6 |

Both diagnostics are clean, with no synthetic noise.

There is a geometric issue requiring an explicit implementation decision. The retained gallery sets are not closed under every requested view offset. For example, a 30° shift cannot map every four-template gallery pose to another retained template.

I used a shared latent gallery phase over the original 24 possible phases. Each requested view is matched to the nearest retained circular template for that phase, with deterministic ties resolved forward. The class score minimizes the summed distance over that shared phase. No discarded gallery images are accessed by the sparse matcher.

This preserves a common-pose constraint while permitting all requested spacings.

Sparse galleries remove the systematic availability of a 5° gallery neighbor for every query. Some individual queries still have such a neighbor. The clean sparse experiment therefore greatly reduces the near-duplicate artifact without eliminating every possible near-neighbor.

### Calibration and policy fitting

All stress-test temperatures are finite and determined exclusively using calibration data.

- Finite convex optima were solved independently by subset size.
- For perfectly separable calibration subsets, the finite fallback was the fitted single-view inverse temperature.
- For exact duplicates, the common-pose score scales with subset size, so inverse temperature scales inversely with subset size.
- Late fusion averages calibrated probabilities.
- All policy action decisions use calibration utilities.
- Development utilities are used for scoring and the explicitly retrospective reversal analysis.

The single-view inverse temperatures were:

| Setting | β single |
|---|---:|
| σ=0.15 | 2.31798146 |
| σ=0.30 | 2.13756978 |
| σ=0.50 | 1.44175721 |
| σ=0.75 | 0.79442970 |
| σ=1.00 | 0.46297696 |
| G4 | 0.43277483 |
| G6 | 0.42265300 |
| σ=1.85, exploratory | 0.12854389 |
| σ=2.00, exploratory | 0.10915284 |

The finite fallback affects some of the easy low-noise multiview subsets. The severe-noise and sparse-gallery cases have ordinary finite calibration optima.

## 8.2 Stress-test compute accounting

| In-memory execution | Measured process CPU |
|---|---:|
| Complete requested five-level noise and sparse-gallery grid | 46.58 s |
| Additional severe-noise probe | 14.33 s |
| Repeat with object bootstrap, direct policy checks and both severe conditions | 60.85 s |
| **Aggregate** | **121.77 s** |
| Allowed | 180.00 s |

All runs remained single-threaded. The stress test used exact historical multinomial probabilities throughout. No simulated historical controller trajectories were needed.

---

# 9. Complete stress-test results

## Reading the tables

- **C** denotes `common_pose`.
- **L** denotes `late_probability`.
- **I** denotes 0° independent-noise repeated acquisition.
- **D** denotes 0° exact packet duplication.
- Accuracy is development top-1 percentage.
- The two-view result averages the three possible delivered pairs.
- NLL reduction is measured in nats.
- \(V_{AAA}\) is equal-prior expected normalized AAA utility.
- The reversal interval uses the registered 0.01 grid and minimum margin 0.002.
- **Mid** gives Full − Six / Full − Static at the arithmetic midpoint of the reported interval.
- **Max** gives the respective maxima over the complete registered weight grid.
- **All controller gain columns are multiplied by 1,000.** A displayed 2.5206 means an actual normalized utility gain of 0.0025206.
- Midpoints between two grid weights are evaluated exactly using the same calibrated policy and multinomial law. The maxima remain restricted to the original 100 weights.

## 9.1 Single-view baselines and exact-duplicate controls

Every distinct-view setting below shares its corresponding single-view baseline in this table.

For the exact duplicate, one-, two- and three-view accuracy and NLL reduction are identical.

| Setting | Single / duplicate accuracy | Single / duplicate nats | D κ₃ | D \(V_{AAA}\) |
|---|---:|---:|---:|---:|
| σ=0.15 | 99.93056% | 4.60121 | 1 | 0.687500 |
| σ=0.30 | 99.61111% | 4.59443 | 1 | 0.687500 |
| σ=0.50 | 97.94444% | 4.54626 | 1 | 0.687500 |
| σ=0.75 | 88.83333% | 4.26686 | 1 | 0.687500 |
| σ=1.00 | 70.51389% | 3.67384 | 1 | 0.687500 |
| G4 | 85.00000% | 3.88919 | 1 | 0.687500 |
| G6 | 91.62500% | 4.01845 | 1 | 0.687500 |
| σ=1.85 | 24.51389% | 1.70677 | 1 | 0.687500 |
| σ=2.00 | 20.51389% | 1.49606 | 1 | 0.687500 |

For **both receiver families at every noise and gallery setting**, the exact-duplicate controller results are identical:

| Duplicate metric | Result |
|---|---:|
| Robust interval | [0.07, 0.18] |
| Arithmetic midpoint | 0.125 |
| Full − Six at midpoint | 0.0039258 |
| Full − Static at midpoint | 0.0127288 |
| Maximum grid Full − Six | 0.0038757 |
| Maximum grid Full − Static | 0.0115051 |
| Full − Six at registered \(w=0.12\) | 0.0038757 |
| Full − Static at registered \(w=0.12\) | 0.0115051 |

With clean sparse galleries, independent-noise repetition and exact duplication coincide because the noise variance is zero. These results cover both 0° controls for G4 and G6.

## 9.2 A — Gaussian sensor noise, recognition and interaction

| σ | RX | View | Acc. 2 / 3 (%) | Nats 2 / 3 | κ₃ | \(V_{AAA}\) |
|---:|---|---|---:|---:|---:|---:|
| 0.15 | C | I | 99.94 / 99.92 | 4.60188 / 4.60206 | 0.999750 | 0.687585 |
| | C | 30° | 99.99 / 100.00 | 4.60436 / 4.60492 | 0.998751 | 0.687880 |
| | C | 60° | 100.00 / 100.00 | 4.60492 / 4.60517 | 0.998445 | 0.687920 |
| | C | 120° | 100.00 / 100.00 | 4.60517 / 4.60517 | 0.998280 | 0.687930 |
| | L | I | 99.94 / 99.92 | 4.60153 / 4.60167 | 0.999896 | 0.687544 |
| | L | 30° | 99.99 / 100.00 | 4.60185 / 4.60194 | 0.999744 | 0.687575 |
| | L | 60° | 100.00 / 100.00 | 4.60195 / 4.60206 | 0.999705 | 0.687588 |
| | L | 120° | 100.00 / 100.00 | 4.60200 / 4.60212 | 0.999684 | 0.687594 |
| 0.30 | C | I | 99.83 / 99.92 | 4.60000 / 4.60144 | 0.997889 | 0.688204 |
| | C | 30° | 99.93 / 99.97 | 4.60380 / 4.60466 | 0.996110 | 0.688578 |
| | C | 60° | 99.97 / 100.00 | 4.60472 / 4.60517 | 0.995619 | 0.688650 |
| | C | 120° | 100.00 / 100.00 | 4.60514 / 4.60517 | 0.995344 | 0.688667 |
| | L | I | 99.82 / 99.83 | 4.59669 / 4.59722 | 0.999135 | 0.687782 |
| | L | 30° | 99.90 / 99.96 | 4.59729 / 4.59760 | 0.998824 | 0.687832 |
| | L | 60° | 99.96 / 100.00 | 4.59750 / 4.59783 | 0.998740 | 0.687856 |
| | L | 120° | 100.00 / 100.00 | 4.59763 / 4.59797 | 0.998683 | 0.687871 |
| 0.50 | C | I | 99.53 / 99.75 | 4.59053 / 4.59786 | 0.982139 | 0.692872 |
| | C | 30° | 99.76 / 99.92 | 4.59867 / 4.60323 | 0.977950 | 0.693577 |
| | C | 60° | 99.81 / 99.99 | 4.60044 / 4.60449 | 0.977058 | 0.693737 |
| | C | 120° | 99.83 / 100.00 | 4.60215 / 4.60486 | 0.976008 | 0.693833 |
| | L | I | 99.25 / 99.50 | 4.56076 / 4.56374 | 0.994274 | 0.689299 |
| | L | 30° | 99.51 / 99.71 | 4.56257 / 4.56499 | 0.993356 | 0.689460 |
| | L | 60° | 99.50 / 99.82 | 4.56289 / 4.56541 | 0.993237 | 0.689502 |
| | L | 120° | 99.60 / 99.92 | 4.56356 / 4.56589 | 0.992907 | 0.689563 |
| 0.75 | C | I | 97.25 / 99.00 | 4.53013 / 4.57533 | 0.887186 | 0.721662 |
| | C | 30° | 98.15 / 99.42 | 4.55658 / 4.59209 | 0.872520 | 0.724051 |
| | C | 60° | 98.44 / 99.67 | 4.56401 / 4.59457 | 0.867878 | 0.724559 |
| | C | 120° | 98.44 / 99.63 | 4.56417 / 4.59548 | 0.867979 | 0.724633 |
| | L | I | 95.19 / 97.38 | 4.36263 / 4.38040 | 0.959275 | 0.700024 |
| | L | 30° | 95.63 / 98.18 | 4.36935 / 4.38684 | 0.956055 | 0.700792 |
| | L | 60° | 95.88 / 98.43 | 4.36931 / 4.38806 | 0.956373 | 0.700879 |
| | L | 120° | 95.88 / 98.50 | 4.36797 / 4.38746 | 0.957170 | 0.700776 |
| 1.00 | C | I | 91.00 / 95.54 | 4.34384 / 4.49131 | 0.675396 | 0.791230 |
| | C | 30° | 92.71 / 97.40 | 4.39999 / 4.53746 | 0.642105 | 0.798021 |
| | C | 60° | 93.50 / 97.97 | 4.41969 / 4.54880 | 0.629108 | 0.799991 |
| | C | 120° | 93.72 / 98.13 | 4.41934 / 4.54774 | 0.629104 | 0.799883 |
| | L | I | 83.32 / 89.13 | 3.90884 / 3.96421 | 0.887137 | 0.724193 |
| | L | 30° | 84.46 / 91.35 | 3.92267 / 3.98064 | 0.880315 | 0.726296 |
| | L | 60° | 85.22 / 91.97 | 3.92601 / 3.98540 | 0.878885 | 0.726872 |
| | L | 120° | 85.14 / 91.96 | 3.92377 / 3.98486 | 0.880565 | 0.726712 |

### A — Exact H=16 allocation results

All gain columns below use units of \(10^{-3}\) normalized utility.

| σ | RX | View | Robust \(w\) | Mid \(w\) | Mid Six / Static | Max Six / Static |
|---:|---|---|---|---:|---:|---:|
| 0.15 | C | I | .07–.18 | .125 | 3.9246 / 12.7107 | 3.8757 / 11.5167 |
| | C | 30° | .07–.18 | .125 | 3.9198 / 12.6437 | 3.8754 / 11.5577 |
| | C | 60° | .07–.18 | .125 | 3.9187 / 12.6460 | 3.8738 / 11.5476 |
| | C | 120° | .07–.18 | .125 | 3.9183 / 12.6541 | 3.8725 / 11.5355 |
| | L | I | .07–.18 | .125 | 3.9252 / 12.7184 | 3.8759 / 11.5128 |
| | L | 30° | .07–.18 | .125 | 3.9246 / 12.7125 | 3.8756 / 11.5147 |
| | L | 60° | .07–.18 | .125 | 3.9244 / 12.7104 | 3.8755 / 11.5158 |
| | L | 120° | .07–.18 | .125 | 3.9243 / 12.7102 | 3.8755 / 11.5155 |
| 0.30 | C | I | .07–.18 | .125 | 3.9153 / 12.5795 | 3.8751 / 11.5994 |
| | C | 30° | .07–.18 | .125 | 3.9073 / 12.5118 | 3.8708 / 11.6214 |
| | C | 60° | .07–.18 | .125 | 3.9055 / 12.5115 | 3.8685 / 11.6092 |
| | C | 120° | .07–.18 | .125 | 3.9050 / 12.5254 | 3.8664 / 11.5885 |
| | L | I | .07–.18 | .125 | 3.9217 / 12.6698 | 3.8756 / 11.5416 |
| | L | 30° | .07–.18 | .125 | 3.9205 / 12.6623 | 3.8746 / 11.5411 |
| | L | 60° | .07–.18 | .125 | 3.9201 / 12.6578 | 3.8745 / 11.5434 |
| | L | 120° | .07–.18 | .125 | 3.9198 / 12.6578 | 3.8742 / 11.5420 |
| 0.50 | C | I | .08–.18 | .130 | 3.8457 / 12.1184 | 3.8457 / 12.1184 |
| | C | 30° | .08–.18 | .130 | 3.8304 / 12.1008 | 3.8304 / 12.1008 |
| | C | 60° | .08–.18 | .130 | 3.8276 / 12.1118 | 3.8276 / 12.1118 |
| | C | 120° | .08–.18 | .130 | 3.8217 / 12.0413 | 3.8217 / 12.0413 |
| | L | I | .07–.18 | .125 | 3.8961 / 12.3595 | 3.8714 / 11.7256 |
| | L | 30° | .07–.18 | .125 | 3.8923 / 12.3424 | 3.8680 / 11.7193 |
| | L | 60° | .07–.18 | .125 | 3.8912 / 12.3196 | 3.8686 / 11.7388 |
| | L | 120° | .07–.18 | .125 | 3.8902 / 12.3258 | 3.8668 / 11.7243 |
| 0.75 | C | I | .10–.19 | .145 | 3.4691 / 10.7900 | 3.4594 / 10.5675 |
| | C | 30° | .10–.19 | .145 | 3.4039 / 10.4138 | 3.4105 / 10.5702 |
| | C | 60° | .10–.19 | .145 | 3.3964 / 10.5773 | 3.3853 / 10.2862 |
| | C | 120° | .10–.19 | .145 | 3.3940 / 10.5554 | 3.3833 / 10.3135 |
| | L | I | .08–.18 | .130 | 3.7408 / 11.4213 | 3.7408 / 11.4213 |
| | L | 30° | .08–.18 | .130 | 3.7228 / 11.2813 | 3.7228 / 11.2813 |
| | L | 60° | .08–.18 | .130 | 3.7239 / 11.2828 | 3.7239 / 11.2828 |
| | L | 120° | .08–.18 | .130 | 3.7249 / 11.2574 | 3.7249 / 11.2574 |
| 1.00 | C | I | .16–.23 | .195 | 2.6476 / 8.4297 | 2.6006 / 7.5412 |
| | C | 30° | .17–.23 | .200 | 2.5206 / 8.1261 | 2.5206 / 8.1261 |
| | C | 60° | .17–.23 | .200 | 2.4573 / 7.4450 | 2.4573 / 7.4450 |
| | C | 120° | .17–.23 | .200 | 2.4525 / 7.4115 | 2.4525 / 7.4115 |
| | L | I | .10–.20 | .150 | 3.4809 / 11.1912 | 3.4809 / 11.1912 |
| | L | 30° | .11–.20 | .155 | 3.4363 / 10.5296 | 3.4406 / 10.6526 |
| | L | 60° | .11–.20 | .155 | 3.4270 / 10.4595 | 3.4366 / 10.6869 |
| | L | 120° | .11–.20 | .155 | 3.4387 / 10.5695 | 3.4404 / 10.6187 |

**Finding A:** Across the requested noise grid, common-pose κ₃ decreases from approximately 0.998 to 0.629 as genuinely complementary information becomes useful. The reversal survives, but its width and incremental causal gain decrease substantially.

Late probability fusion retains larger κ₃ values while delivering weaker multiview recognition at high noise.

---

## 9.3 B — Sparse wide-baseline gallery results

These evaluations use clean images.

| Gallery | RX | View | Acc. 2 / 3 (%) | Nats 2 / 3 | κ₃ | \(V_{AAA}\) |
|---|---|---|---:|---:|---:|---:|
| G4 | C | 30° | 92.10 / 94.96 | 4.24453 / 4.39873 | 0.856918 | 0.745573 |
| G4 | C | 60° | 92.63 / 91.25 | 4.25597 / 4.27279 | 0.815711 | 0.736005 |
| G4 | C | 120° | 91.96 / 92.00 | 4.25690 / 4.28910 | 0.819188 | 0.737361 |
| G4 | L | 30° | 93.44 / 97.21 | 4.17417 / 4.22700 | 0.867033 | 0.728383 |
| G4 | L | 60° | 93.28 / 97.38 | 4.15057 / 4.23477 | 0.887238 | 0.727869 |
| G4 | L | 120° | 93.00 / 98.38 | 4.15499 / 4.23533 | 0.883970 | 0.728127 |
| G6 | C | 30° | 95.42 / 98.58 | 4.42134 / 4.56280 | 0.834682 | 0.748630 |
| G6 | C | 60° | 94.51 / 96.96 | 4.39410 / 4.49360 | 0.837803 | 0.741978 |
| G6 | C | 120° | 95.04 / 97.25 | 4.40898 / 4.51227 | 0.831340 | 0.744124 |
| G6 | L | 30° | 96.81 / 99.58 | 4.32468 / 4.34589 | 0.852868 | 0.727252 |
| G6 | L | 60° | 93.96 / 96.50 | 4.28818 / 4.30952 | 0.871069 | 0.722721 |
| G6 | L | 120° | 93.88 / 96.75 | 4.28784 / 4.30894 | 0.871178 | 0.722659 |

### B — Exact H=16 allocation results

Gain units are \(10^{-3}\).

| Gallery | RX | View | Robust \(w\) | Mid \(w\) | Mid Six / Static | Max Six / Static |
|---|---|---|---|---:|---:|---:|
| G4 | C | 30° | .13–.22 | .175 | 3.3578 / 10.5868 | 3.3315 / 10.0024 |
| G4 | C | 60° | .11–.19 | .150 | 3.1937 / 10.0541 | 3.1937 / 10.0541 |
| G4 | C | 120° | .11–.20 | .155 | 3.2085 / 10.1352 | 3.1795 / 9.4940 |
| G4 | L | 30° | .10–.19 | .145 | 3.3609 / 9.9791 | 3.4011 / 10.8691 |
| G4 | L | 60° | .11–.20 | .155 | 3.4791 / 11.1068 | 3.4419 / 10.2554 |
| G4 | L | 120° | .11–.20 | .155 | 3.4706 / 11.2527 | 3.4163 / 10.0298 |
| G6 | C | 30° | .13–.21 | .170 | 3.2828 / 10.9932 | 3.2828 / 10.9932 |
| G6 | C | 60° | .12–.21 | .165 | 3.2968 / 10.5952 | 3.2444 / 9.5100 |
| G6 | C | 120° | .12–.21 | .165 | 3.2625 / 10.4933 | 3.2140 / 9.4472 |
| G6 | L | 30° | .10–.19 | .145 | 3.3432 / 10.6004 | 3.3111 / 9.8864 |
| G6 | L | 60° | .10–.19 | .145 | 3.4208 / 11.0708 | 3.3680 / 9.8816 |
| G6 | L | 120° | .10–.19 | .145 | 3.4214 / 11.0790 | 3.3663 / 9.8763 |

**Finding B:** Removing most near-gallery neighbors without synthetic noise produces genuine multiview accuracy improvements. The third-order interaction remains substantial, approximately 0.816–0.887, and remains consistently below the exact-duplicate value.

There is also a geometry-sensitive failure worth preserving. With G4 at 60°, common-pose top-1 accuracy falls from 92.63% for two views to 91.25% for three. The mean NLL reduction still improves slightly. This illustrates the sensitivity of sparse common-pose recognition to template-angle approximation and the distinction between accuracy and calibrated log loss.

---

# 10. Exploratory severe-noise diagnostics — The interaction can reverse sign

These two additional conditions establish the requested lower-accuracy stress range. They are exploratory and were selected after discovering that \(\sigma=1.00\) still gave 70.51% accuracy.

## 10.1 Recognition, interaction and total utility

| σ | RX | View | Acc. 2 / 3 (%) | Nats 2 / 3 | κ₃ | \(V_{AAA}\) |
|---:|---|---|---:|---:|---:|---:|
| 1.85 | C | I | 48.39 / 64.08 | 2.82952 / 3.47760 | +0.064064 | 1.135073 |
| | C | 30° | 50.98 / 69.44 | 2.91910 / 3.61429 | **−0.013300** | 1.169941 |
| | C | 60° | 52.73 / 71.88 | 2.96701 / 3.68987 | **−0.053241** | 1.189043 |
| | C | 120° | 51.94 / 71.42 | 2.95972 / 3.67981 | **−0.046322** | 1.186400 |
| | L | I | 34.18 / 41.83 | 2.05095 / 2.16889 | +0.665791 | 0.809923 |
| | L | 30° | 35.22 / 43.14 | 2.05975 / 2.18241 | +0.658243 | 0.813365 |
| | L | 60° | 35.38 / 43.94 | 2.06598 / 2.19244 | +0.653163 | 0.815886 |
| | L | 120° | 35.51 / 43.50 | 2.06759 / 2.19550 | +0.652117 | 0.816624 |
| 2.00 | C | I | 42.10 / 57.63 | 2.56276 / 3.23672 | +0.024492 | 1.184778 |
| | C | 30° | 44.29 / 62.90 | 2.64399 / 3.37088 | **−0.048731** | 1.222984 |
| | C | 60° | 45.87 / 65.25 | 2.68969 / 3.44853 | **−0.088468** | 1.244931 |
| | C | 120° | 45.24 / 64.71 | 2.68101 / 3.43641 | **−0.079164** | 1.241312 |
| | L | I | 28.89 / 36.00 | 1.82267 / 1.93687 | +0.639718 | 0.820509 |
| | L | 30° | 30.11 / 37.86 | 1.83091 / 1.94940 | +0.631557 | 0.824159 |
| | L | 60° | 30.46 / 38.22 | 1.83612 / 1.95811 | +0.626939 | 0.826632 |
| | L | 120° | 30.22 / 38.17 | 1.83777 / 1.96095 | +0.625524 | 0.827433 |

Normalized AAA utility can exceed one because normalization divides by the corresponding single-view NLL reduction. The absolute NLL reductions remain bounded by \(\log 100\).

## 10.2 Severe-noise H=16 allocation results

Gain units are \(10^{-3}\). A dash means that no grid weight meets the two-sided 0.002 action-margin requirement.

| σ | RX | View | Robust \(w\) | Mid \(w\) | Mid Six / Static | Max Six / Static |
|---:|---|---|---|---:|---:|---:|
| 1.85 | C | I | — | — | — | 0.4337 / 2.4631 |
| | C | 30° | — | — | — | 0 / 0 |
| | C | 60° | — | — | — | 0 / 0 |
| | C | 120° | — | — | — | 0 / 0 |
| | L | I | .19–.25 | .220 | 2.6217 / 8.1301 | 2.6217 / 8.1301 |
| | L | 30° | .19–.25 | .220 | 2.6067 / 9.0698 | 2.6067 / 9.0698 |
| | L | 60° | .19–.26 | .225 | 2.5861 / 8.1333 | 2.5813 / 9.3654 |
| | L | 120° | .19–.26 | .225 | 2.6184 / 8.2201 | 2.5969 / 9.4532 |
| 2.00 | C | I | — | — | — | 0 / 0 |
| | C | 30° | — | — | — | 0 / 0 |
| | C | 60° | [.64, .64] | .640 | 0.4677 / 1.2401 | 0.4677 / 1.2401 |
| | C | 120° | — | — | — | 0.5388 / 1.2046 |
| | L | I | .20–.26 | .230 | 2.5082 / 7.4753 | 2.5082 / 7.4753 |
| | L | 30° | .20–.26 | .230 | 2.5079 / 8.4115 | 2.5079 / 8.4115 |
| | L | 60° | .20–.26 | .230 | 2.5092 / 8.7672 | 2.5092 / 8.7672 |
| | L | 120° | .20–.26 | .230 | 2.5362 / 8.8239 | 2.5362 / 8.8239 |

The zero maxima correspond to zero or numerical-roundoff-sized positive gains. Some weights produce negative realized differences because calibration-selected decisions can generalize imperfectly to development utilities.

### The decisive counterexample

At \(\sigma=1.85\), 60° common-pose fusion:

- Single-view accuracy is **24.51%**.
- Two-view accuracy is **52.73%**.
- Three-view accuracy is **71.88%**.
- Three-view NLL reduction increases from 1.70677 to 3.68987 nats.
- Normalized AAA utility rises from 0.687500 for repetition to **1.189043** for distinct views.
- κ₃ falls from \(+1\) to **−0.053241**.
- The robust allocation interval disappears.
- Maximum registered-grid Full − Six falls to zero.

This is strong evidence of a separation between **valuable active perception** and **valuable higher-order outage adaptation**.

## 10.3 Object-level uncertainty in the sign change

I repeated the diagnostics using 1,000 paired, renormalized object bootstrap samples with seed 2206.

| σ | Common-pose setting | κ₃ | 95% bootstrap CI |
|---:|---|---:|---|
| 1.85 | Independent repeat | +0.06406 | [+0.00809, +0.11902] |
| 1.85 | 30° | −0.01330 | [−0.06830, +0.04141] |
| 1.85 | 60° | −0.05324 | [−0.10662, +0.00291] |
| 1.85 | 120° | −0.04632 | [−0.09734, +0.00787] |
| 2.00 | Independent repeat | +0.02449 | [−0.03340, +0.08209] |
| 2.00 | 30° | −0.04873 | [−0.10490, +0.00352] |
| 2.00 | 60° | **−0.08847** | **[−0.14385, −0.03660]** |
| 2.00 | 120° | **−0.07916** | **[−0.13183, −0.02723]** |

At \(\sigma=1.85\), the negative point estimates have uncertainty intervals crossing zero.

At \(\sigma=2.00\), 60° and 120° provide exploratory object-bootstrap evidence for negative interaction.

The isolated 60° reversal at \(w=0.64\) has only **20.6% joint bootstrap sign support**. Its direction is AAA in L and AAB in H, opposite the clean pilot. It fails the registered three-consecutive-weight, bootstrap and causal-gain requirements.

These intervals are conditional on the realized noise and fitted temperatures. They do not include independent noise-seed uncertainty or calibration refitting uncertainty.

---

# 11. Critical comparison — Complementarity versus repetition

## 11.1 Does real multiview sensing yield a larger higher-order effect?

**Generally smaller.**

The following comparison uses 60° common-pose fusion and exact packet repetition.

| Condition | Single accuracy | Three-view accuracy | κ₃ | Max Full − Six | AAA utility |
|---|---:|---:|---:|---:|---:|
| Exact repetition | Varies | Same as single | **1.000000** | **0.0038757** | 0.687500 |
| Clean full gallery | 99.96% | 100.00% | 0.998714 | 0.0038734 | 0.687822 |
| σ=0.50 | 97.94% | 99.99% | 0.977058 | 0.0038276 | 0.693737 |
| σ=0.75 | 88.83% | 99.67% | 0.867878 | 0.0033853 | 0.724559 |
| G4 | 85.00% | 91.25% | 0.815711 | 0.0031937 | 0.736005 |
| G6 | 91.63% | 96.96% | 0.837803 | 0.0032444 | 0.741978 |
| σ=1.00 | 70.51% | 97.97% | 0.629108 | 0.0024573 | 0.799991 |
| σ=1.85 | 24.51% | 71.88% | −0.053241 | 0.0000000 | 1.189043 |
| σ=2.00 | 20.51% | 65.25% | −0.088468 | 0.0004677 | 1.244931 |

The saturation control reproduces almost the entire clean effect. As complementary evidence becomes more valuable, higher-order allocation gains diminish.

## 11.2 Does AAA with distinct views beat AAA with identical copies?

**Yes. Every tested distinct-view stress configuration improved equal-prior normalized AAA utility over exact duplication.**

For example:

| Condition | Duplicate AAA | Independent-repeat AAA | Distinct 60° AAA | Distinct − duplicate |
|---|---:|---:|---:|---:|
| σ=0.50, C | 0.687500 | 0.692872 | 0.693737 | +0.006237 |
| σ=0.75, C | 0.687500 | 0.721662 | 0.724559 | +0.037059 |
| σ=1.00, C | 0.687500 | 0.791230 | 0.799991 | +0.112491 |
| G4, C | 0.687500 | 0.687500 | 0.736005 | +0.048505 |
| G6, C | 0.687500 | 0.687500 | 0.741978 | +0.054478 |
| σ=1.85, C | 0.687500 | 1.135073 | 1.189043 | +0.501543 |
| σ=2.00, C | 0.687500 | 1.184778 | 1.244931 | +0.557431 |

The independent-noise repeat control reveals another confounder.

At \(\sigma=1.00\), common-pose 60°:

\[
V_{\rm distinct}-V_{\rm duplicate}
=0.112491,
\]

while

\[
V_{\rm independent\ repeat}-V_{\rm duplicate}
=0.103730.
\]

Approximately **92.2%** of the distinct-versus-duplicate utility improvement is already attainable through independent recapture of the same pose in this condition.

The remaining benefit from angular diversity is approximately 0.008761 normalized utility.

Future comparisons should retain both controls:

1. Exact packet repetition isolates delivery redundancy.
2. Independent recapture isolates the benefit of averaging independent sensor noise.

## 11.3 Receiver-specific trade-off

At \(\sigma=1.00\), 60°:

| Quantity | Common pose | Late probability |
|---|---:|---:|
| Three-view accuracy | **97.97%** | 91.97% |
| Three-view NLL reduction | **4.54880** | 3.98540 |
| Normalized AAA utility | **0.799991** | 0.726872 |
| κ₃ | 0.629108 | **0.878885** |
| Maximum Full − Six | 0.0024573 | **0.0034366** |

A stronger perception receiver can exhibit a weaker higher-order history advantage.

The severe-noise conditions make this divergence particularly pronounced. Common-pose fusion captures much more complementary information, while arithmetic late fusion preserves considerably more of the redundancy-driven interaction.

---

# 12. Mathematical explanation of the newly exposed barrier

## 12.1 Separating redundancy from complementary perception

Let

\[
a=\frac{\overline U_2}{\overline U_1},
\qquad
b=\frac{U_3}{\overline U_1},
\]

where \(\overline U_2\) averages the three two-view subsets.

For the normalized utility,

\[
\boxed{\kappa_3=3-3a+b.}
\]

Define the normalized incremental visual gains

\[
g_2=a-1,\qquad g_3=b-a.
\]

Then

\[
\boxed{\kappa_3=1-2g_2+g_3.}
\]

This identity explains the stress-test behavior.

| Fusion behavior | Resulting κ₃ |
|---|---:|
| Exact redundancy, \(g_2=g_3=0\) | 1 |
| Strong second-view gain, weak third-view gain | Decreases |
| \(2g_2-g_3=1\) | 0 |
| \(2g_2-g_3>1\) | Negative |

The clean pilot has almost zero incremental visual gain and therefore lies close to the pure-redundancy endpoint.

In the severe-noise common-pose diagnostic, the second view can recover enough information to cross the zero-interaction boundary.

This is an exact finite-difference relationship. It does not assert that every possible multiview system must follow the same monotonic trend.

## 12.2 An exact barrier on robust reversal width

For this allocation contract, AAB depends only on first- and second-order delivery moments. Its expected value is identical in the two regimes.

Define \(c_e\) as the expected value of adding the third A acquisition before subtracting the B opportunity cost.

With normalized single-view utility,

\[
D_e(w)=c_e-\frac12w.
\]

The channel identity gives

\[
c_H-c_L=\frac1{16}\kappa_3.
\]

The width of the unconstrained continuous sign-reversal interval therefore equals

\[
\boxed{W_{\rm sign}=\frac{|\kappa_3|}{8}.}
\]

With a required action margin \(m=0.002\) in both regimes, the available continuous width before clipping to the weight domain becomes

\[
\boxed{
W_{\rm robust}
=
\max\left(0,\frac{|\kappa_3|}{8}-0.008\right).
}
\]

Two immediate necessary conditions follow.

### Any robust reversal

A nonempty robust interval requires

\[
|\kappa_3|\ge 0.064.
\]

Below this value, even a continuous choice of weight cannot achieve the required two-sided margin.

### Three consecutive registered weights

Three consecutive grid weights require a span of at least 0.02. Consequently,

\[
\frac{|\kappa_3|}{8}-0.008\ge0.02,
\]

which gives

\[
\boxed{|\kappa_3|\ge0.224.}
\]

This is necessary, with grid alignment, domain boundaries and bootstrap support imposing additional restrictions.

**The review's S2 threshold of 0.08 is substantially weaker than the interaction magnitude necessary to pass S3.**

A receiver with \(|\kappa_3|=0.10\) can survive the S2 interaction screen while being mathematically incapable of passing the registered three-weight S3 requirement.

The severe-noise results directly illustrate this gap.

## 12.3 Why repetition is so difficult to beat on Full − Six

At the ideal balanced action midpoint, assuming aligned calibration and evaluation decision boundaries, the regime-conditioned action difference has magnitude

\[
\frac{|\kappa_3|}{32}.
\]

The optimal controller then chooses between the two actions using the regime posterior.

The incremental value of full history over six-count history at that midpoint is

\[
G_{\rm full-six}=
\frac{|\kappa_3|}{32}
\left(A_{\rm full}-A_{\rm six}\right).
\]

At H=16,

\[
A_{\rm full}-A_{\rm six}
=0.1256248661653247.
\]

Hence

\[
\boxed{
G_{\rm full-six}
=
0.0039257770676664\,|\kappa_3|
}
\]

at the ideal aligned midpoint.

Exact duplication attains the corresponding value at \(w=0.125\).

This predicts much of the observed decline as κ₃ shrinks. For example, \(\kappa_3\approx0.629\) predicts approximately 0.00247, close to the measured 0.00246.

This is a midpoint identity under the stated alignment assumptions. Calibration mismatch, weight discretization and movement away from the ideal midpoint can change the measured gains.

---

# 13. Forensic confounder register

| Issue | Severity | Audit conclusion |
|---|---|---|
| Single-view top-1 saturation | **Critical scientific** | Confirmed |
| Dense 5° gallery neighbors | **Critical scientific** | Confirmed |
| Infinite inverse-temperature boundary | High scientific | Correct implementation, fragile extrapolation |
| Exact duplication reproduces reversal | **Critical scientific** | Confirmed analytically and empirically |
| Distinct views increase κ₃ over duplication | **Unsupported** | Clean common-pose views reduce it |
| Independent recapture explains much of noisy multiview gain | High scientific | Confirmed |
| Empirical six-count controller contains regime information | High | Correctly controlled |
| Conditional shuffle preserves lower-order summaries | High | Verified |
| Calibration/development leakage | Critical implementation | None found |
| Future-mask or true-regime leakage into deployable policies | Critical implementation | None found |
| Adaptive weight cherry-picking in the registered pilot | High | None found |
| CPU budget violation | Critical implementation | None found |
| Locked holdout access | Critical implementation | None found |
| Sparse-gallery angular quantization | Moderate scientific | Requires explicit future registration |
| Noise-seed and calibration-fit uncertainty | Moderate scientific | Remains unresolved |

The original report deserves credit for explicitly acknowledging that duplicated views reproduce the effect. The central issue is scientific attribution, rather than concealed numerical failure.

---

# 14. Final adjudication

## 14.1 Protocol-literal verification

The binding review contract gives the following result.

| Gate | Finding | Decision |
|---|---|---|
| S1 | Exact channel moments, witness, unlocked dataset and split integrity | PASS |
| S2 | Positive single-view utility, κ₃ above threshold and exact decomposition | PASS |
| S3 | Twelve shared robust weights with full paired sign support | PASS |
| S4 | Exact history enumeration, required causal gains and shuffle removal | PASS |
| S5 | Required receivers, duplicate control, baselines and compute compliance | PASS |

# **UPHOLD PASS**

Rejecting the registered pilot solely because the duplicate control succeeds would impose a new retrospective kill criterion. The review required that control to be measured and interpreted. It did not require distinct views to outperform duplication on the higher-order effect.

## 14.2 Scientific scope — Narrowed Law 22

The defensible scientific statement is:

> **Law 22 — Third-order delivery sensitivity of subset-valued allocation.**  
> For three packet deliveries under two exchangeable laws sharing all single and pair moments, the difference in expected subset utility is exactly the triple-success probability difference multiplied by the third finite difference of that utility. Under the specified one-block acquisition deadline, an allocation competing against a lower-order-moment-dependent alternative can reverse across regimes whenever the resulting displacement straddles its opportunity cost. Persistent channel history can make this reversal causally exploitable beyond optimal empirical single- and pair-count inference.

For the evaluated laws,

\[
\boxed{
\mathbb E_H[\tilde U]-\mathbb E_L[\tilde U]
=
0.0625\,\kappa_3.
}
\]

The real-data result establishes that this mechanism survives the specified COIL-100 receiver and remains measurable against the strong restricted-history Bayesian baseline.

The evidence does **not** establish any of the following broader claims:

- Complementary multiview perception creates the clean higher-order advantage.
- Active sensing intrinsically amplifies higher-order outage sensitivity.
- Distinct viewpoints deliver a larger Full − Six benefit than packet repetition.
- Stronger perception necessarily creates greater demand for higher-order channel inference.
- The current result generalizes to unrestricted coding, interleaving or practical deployment settings.

## 14.3 New discovery — A complementarity–redundancy barrier

The strongest new result of the independent stress test is:

\[
\boxed{\kappa_3=1-2g_2+g_3.}
\]

For these receivers, increasing complementary multiview information frequently improves total task utility while reducing third-order delivery sensitivity.

Three separate phenomena are now experimentally distinguishable:

1. **Delivery redundancy.** Exact repeated packets give maximal observed interaction and strong higher-order allocation gains.
2. **Independent measurement improvement.** Recapturing the same pose with independent noise improves perception substantially without requiring angular diversity.
3. **Angular complementarity.** Distinct poses further improve perception and can drive the third finite difference toward zero or below it.

The severe-noise common-pose result demonstrates the possibility of a high-value sensing task with almost no exploitable higher-order allocation advantage.

That is the most promising scientific direction emerging from this audit.

## 14.4 Confirmation gating

# **NO — OPEN ZERO LOCKED HOLDOUTS.**

The current pilot warrants a further development-stage scientific review. Confirmation remains premature.

A subsequent independently authorized development experiment should freeze:

- A non-saturated recognition regime.
- Exact duplication and independent same-pose recapture as separate mandatory controls.
- The sparse common-pose matching convention.
- A finite calibration rule valid under separation.
- Multiple independent noise seeds and object-level uncertainty.
- Separate endpoints for total task utility and incremental historical decision value.
- An explicit test of interaction collapse and sign reversal.
- A scientifically meaningful criterion for attributing an advantage specifically to angular diversity.

The newly observed negative interactions should be treated as exploratory until independently replicated under such a frozen design.

---

## Final audit disposition

| Field | Final value |
|---|---|
| Audit identifier | `R22-AUDIT` |
| Pilot identifier | `R22-EXP-P1-PILOT` |
| Literal verdict | **UPHOLD PASS** |
| Numerical reproducibility | **VERIFIED** |
| Scientific attribution | **NARROWED** |
| Saturation confounder | **CONFIRMED** |
| Redundancy explanation | **CONFIRMED** |
| Non-saturated interaction shrinkage | **CONFIRMED** |
| Negative κ₃ | **OBSERVED EXPLORATORILY** |
| Automatic confirmation authorization | **DENIED** |
| Locked holdouts opened | **0/18** |
| GPU consumption | **0.0 GPU-min** |
| Stress-test CPU | **121.77 / 180 s** |
| Files written | **0** |
| Git commands executed | **0** |

**Bottom line:** The pilot successfully verifies higher-order delivery-sensitive allocation. Its clean performance is dominated by packet-survival redundancy. The more consequential discovery is that genuinely useful multiview complementarity can weaken, eliminate or reverse the very higher-order interaction the original experiment sought to exploit.