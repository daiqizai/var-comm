# R17-AUDIT · Independent hostile audit

**VERDICT — UPHOLD `KILL_STOP`**

**Stage 2 remains DENIED. Round 17 closes with 0 survivors.**

The submitted S4, S5 and S6 failures are numerically reproducible. I also discovered a material tie-breaking defect in the matched control that explains most of the reported negative S4 effect. Correcting that defect does not rescue the proposal.

The decisive finding is that even after establishing genuinely dense multiview coverage, the proposed mechanism remains well below the required recovery gain, and paid adaptive 6-bit RS(5,3) wins both clean and forced fifth-view geometry comparisons.

| Audit item | Finding |
|---|---|
| CSV and summary integrity | **PASS** — exact numerical agreement |
| Raw-data reconstruction | **PASS** — all 504 rows reproduced |
| Evaluation-view leakage | **PASS** — none identified |
| Wire accounting | **PASS** — exactly 16,572 B |
| Holdout isolation | **PASS with qualification** — 0/17 observed |
| Matched-control integrity | **DEFECT** — inconsistent tie-breaking |
| Denser multiview sensitivity | **KILL sustained** |
| Analytical quantization boundary | **Verified**, with correction to the review's exponent |

All verification used the specified Python 3.10.12 runtime, NumPy 2.2.6, CPU only, and in-memory computations. The raw-data diagnostic processes consumed approximately **52.83 CPU-seconds combined**, below the requested 60-second ceiling. No Git commands, workspace writes, experiment writes, other scenes or locked holdouts were used.

---

## 1. Exact CSV-to-summary replay

### 1.1 Structural integrity

| Check | Expected | Independently verified |
|---|---:|---:|
| CSV data rows | 504 | 504 |
| Unique erasure patterns | 72 | 72 |
| Methods per pattern | 7 | 7 |
| Duplicate pattern-method keys | 0 | 0 |
| Missing or nonfinite numerical values | 0 | 0 |
| Eligible V4 cells per pattern | 1,039 | 1,039 |
| Total forced evaluation cells per method | 74,808 | 74,808 |
| Zero-support occurrences | 26,807 | 26,807 |
| Laser-valid zero-support occurrences | 3,339 | 3,339 |

Every method has identical paired pattern coverage and identical support denominators.

### 1.2 Independently recomputed metrics

All entries below are percentages. Recovery rates use pooled occurrence counts, matching the registered estimands.

| Method | Clean E_geo ↓ | Forced E_geo ↓ | Zero exact ↑ | Valid exact ↑ | Valid within 3% laser ↑ | Valid within 3% quantized ↑ | max_abs_diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint | 9.5284 | 10.0350 | 95.5870 | 80.9224 | 81.7610 | 81.8808 | 0 |
| Masked-Partner | 9.5284 | 10.0217 | 96.4823 | 80.7727 | 81.6113 | 81.7311 | 0 |
| No-Parity-OwnVis | 9.5284 | 11.9586 | 88.3239 | 24.5583 | 30.5481 | 30.7278 | 0 |
| Permuted-Partner | 9.5284 | 10.1166 | 95.8705 | 80.3235 | 81.2519 | 81.3717 | 0 |
| Global6-RS53 | 23.4841 | 23.4841 | 100.0000 | 100.0000 | 67.8646 | 100.0000 | 0 |
| PaidAdaptive6-RS53 | 8.9509 | 8.9509 | 100.0000 | 100.0000 | 100.0000 | 100.0000 | 0 |
| Hybrid7 | 16.5544 | 16.6560 | 99.5337 | 96.9452 | 97.1249 | 96.9452 | 0 |

**Global `max_abs_diff = 0.0`** against `pilot_summary.json` across all 42 requested method metrics. Every corresponding formatted table entry in `PILOT_REPORT.md` also matches.

I additionally regenerated the raw-data predictions, masks and scores in memory. All 504 CSV records matched field by field, including their floating-point string representations.

### 1.3 Mechanism gains and permutation destruction

Positive gain favors Joint. For error metrics, the sign is reversed.

\[
G_J=100(M_J-M_M),\qquad
D=1-\frac{G_P}{G_J}
\]

The destruction statistic is defined only when the original gain is positive.

| Endpoint | Joint gain, pp | Permuted gain, pp | Destruction | max_abs_diff |
|---|---:|---:|---:|---:|
| Zero exact | −0.895289 | −0.611781 | Undefined | 0 |
| Valid exact | +0.149745 | −0.449236 | 400% | 0 |
| Location-weighted exact | −1.038553 | −0.519277 | Undefined | 0 |
| Valid within 3% laser | +0.149745 | −0.359389 | 340% | 0 |
| Valid within 3% quantized | +0.149745 | −0.359389 | 340% | 0 |
| Forced E_geo improvement | −0.013368 | −0.094910 | Undefined | 0 |

Location-weighted recovery required raw reconstruction because the CSV lacks individual location identifiers.

The 340% and 400% values are mathematically valid under the stated formula. They arise because permutation reverses a very small positive gain. They offer weak evidence of useful physical transfer, especially given the decoder defect below.

---

## 2. Code, provenance and leakage audit

### 2.1 Script and asset integrity

Verified SHA-256 of `run_r17_p1_pilot.py`:

```text
99c8d08bffc2c2c50df4061664508ddafdb1a557b877d8655cfc9a0f03c1b5fd
```

**Exact match** with `pilot_summary.json`.

Additional verification established the following.

- All four calibration SHA-256 values match the supplied manifest.
- All 14 authorized depth maps have exactly 97,542,144 bytes each, consistent with 6048 × 4032 float32 samples.
- Both calibration sets yield identical camera poses.
- The original eligibility index list, mutual overlap matrix, directed overlap counts, support-mask hash and method aggregates reproduce.
- The earlier pass with two empty sources also reproduces its recorded numerical results and CSV SHA-256.

The original compressed archive lies outside the authorized raw-data directory. Its claimed archive SHA-256 and official byte match therefore remain unverified independently. The initial script's historical hash also cannot be independently established from the current script alone.

### 2.2 Depth convention and geometry

| Measurement | Audit result |
|---|---:|
| z_depth comparisons | 28,991 |
| z_depth median relative error | 0.00002912237436 |
| z_depth below 1% error | 98.8928% |
| ray_dist comparisons | 9,910 |
| ray_dist median relative error | 0.07380325568 |
| ray_dist below 1% error | 11.6751% |

These results exactly reproduce the submitted convention test and strongly support the z-depth interpretation.

The prompt's earlier 99.66% figure is not reproduced by the submitted sampling procedure. The pilot correctly reports its own 98.8928% measurement.

### 2.3 V4 information-flow audit

| Possible leakage route | Relevant script lines | Finding |
|---|---|---|
| Source quantization | 253–282, 680–697 | **PASS** — source array contains only V0–V3 |
| Adaptive range | 696 | **PASS** — extrema taken exclusively from positive source depths |
| Visibility costs | 401–409, 462–471, 507 | **PASS** — only C and D observations enter |
| Spatial prior | 425–447, 505–507 | **PASS** — adjacent intact tile borders only |
| Zero-support mask | 472, 497–519 | **PASS** — computed before scoring and made read-only |
| Fifth-view evaluation | 247–251, 521–545 | **PASS** — ground truth used for evaluation |
| Calibration payload | 352–362 | **PASS** — V4 pose transmitted and charged |

V4 clean geometry influences camera selection and denominator construction, as explicitly authorized. Its depth does not enter reconstruction.

The decoder receives only the surviving observations, source-camera calibration, fixed priors and received parity when constructing the candidate costs.

**No evaluation-depth leakage was identified.**

### 2.4 Firewall and holdouts

`DATASETS.csv` contains exactly **17** records marked `locked_confirm_holdout`. The ETH3D `pipes` entry is a separate `clean_dev_pilot` record.

The script implements:

- A positive input allowlist containing four calibration files and 14 depth maps.
- Explicit rejection of paths outside the permitted set.
- `sys.addaudithook` protection for file opening and directory enumeration.
- Python wrappers that explicitly emit `os.stat` and `os.lstat` audit events.
- Disabled CUDA visibility.

The submitted receipt reports zero firewall events. My instrumented raw-data replays also recorded **zero firewall events**.

**Finding — 0/17 locked holdouts observed accessed.**

Qualification: this Python firewall is not an independently attested operating-system access log. Its path checks use normalized absolute paths, and Python-level wrappers do not establish exhaustive native-code mediation. The code, data registry and reproduced execution support the isolation finding. They cannot prove every historical system call retrospectively.

---

## 3. Exact wire and codec audit

### 3.1 Serialized budget

\[
12(5)(256+4)+3(320+4)
=15,600+972
=\boxed{16,572\ \mathrm B}.
\]

| Component | Ordinary methods | Paid adaptive |
|---|---:|---:|
| 60 pose float32s | 240 B | 240 B |
| Shared intrinsics | 16 B | 16 B |
| Two adaptive range float32s | 0 B | 8 B |
| Calibration padding | 64 B | 56 B |
| Calibration header | 4 B | 4 B |
| Three calibration copies | 972 B | 972 B |
| 60 depth packets including headers | 15,600 B | 15,600 B |
| **Total** | **16,572 B** | **16,572 B** |

The adaptive range costs **24 B across the three copies**, accommodated by reducing padding.

All seven methods satisfy the inclusive cap exactly. There are zero spare transmitted bytes.

### 3.2 Codec verification

| Codec | Source bytes per stripe | Protected bytes per stripe | Verification |
|---|---:|---:|---|
| 8-bit RS(5,4) | 1,024 | 1,280 | PASS |
| Global6 RS(5,3) | 768 | 1,280 | PASS |
| Adaptive6 RS(5,3) | 768 | 1,280 | PASS |
| Hybrid7 | 896 | 1,280 | PASS |

I independently reconstructed the serialization using integer bit packing, explicit little-endian float packing and polynomial-shift GF(256) arithmetic. All four serialized stream hashes matched the pilot.

The six-bit generator is

\[
G=
\begin{bmatrix}
1&0&0\\
0&1&0\\
0&0&1\\
1&1&1\\
1&2&4
\end{bmatrix}
\]

over GF(256), with polynomial `0x11d`.

All ten three-row survivor matrices are invertible. The systematic rows and two parity rows provide exact recovery for every two-packet erasure combination.

Verified checks include:

- 393,216 XOR byte-pair cases across six camera pairs.
- 120 two-loss round trips per six-bit method.
- 120 Hybrid7 upper-substripe two-loss round trips.
- All 4,718,592 Joint candidate-pair evaluations.
- Maximum min-sum objective discrepancy of **0**.

### 3.3 Hybrid7 specification discrepancy

The submitted implementation protects **three upper bits** with RS(5,3) and four lower bits with RS(5,4).

That split is correct for equal 128-byte substripes.

\[
1024(3)/8=384=3(128)
\]

\[
1024(4)/8=512=4(128)
\]

The prompt's suggested four-upper-bit allocation cannot fit the specified RS(5,3) substripe. The implementation correctly resolves this inconsistency and documents the choice.

---

## 4. Critical discovery — the code-zero asymmetry is predominantly a tie-breaking defect

### 4.1 Exact decomposition

| Zero-support population | Occurrences | Joint exact | Masked exact | Joint − Masked |
|---|---:|---:|---:|---:|
| Laser-valid | 3,339 | 2,702 | 2,697 | **+5** |
| Invalid, code 0 | 23,468 | 22,922 | 23,167 | **−245** |
| **All** | **26,807** | **25,624** | **25,864** | **−240** |

Therefore,

\[
100\frac{-245+5}{26807}
=\boxed{-0.89528854\ \mathrm{pp}}
\]

and

\[
100\frac{5}{3339}
=\boxed{+0.14974543\ \mathrm{pp}}.
\]

Invalid labels constitute **87.5443%** of the submitted zero-support population.

The raw predictions establish that all 245 lost invalid hits switched from Masked predicting zero to Joint predicting a positive depth. There were zero reverse corrections.

### 4.2 Root cause

At lines 477–479, Joint chooses the smallest minimizing **A** label:

\[
a^*=\arg\min_a F(a,s\oplus a),
\qquad b^*=s\oplus a^*.
\]

At line 486, Masked chooses its B estimate by independently minimizing in ascending **B** label order.

Because XOR generally changes numerical ordering,

\[
\arg\min_b F(s\oplus b,b)
\]

can select a different tied pair even when removing partner visibility has no effect on the relevant objective values.

This is especially consequential when a syndrome is compatible with both assignments \((0,s)\) and \((s,0)\). The two arms can assign the valid symbol to opposite cameras entirely through their tie conventions.

I traced the individual changed predictions.

| Diagnostic | Count |
|---|---:|
| Changed zero-support predictions | 254 |
| Changes with lower partner visibility cost | 11 |
| Changes with unchanged partner visibility cost | 243 |
| Invalid hits lost through tied ordering | **241** |
| Invalid hits lost with actual partner cost reduction | **4** |
| Valid hits gained through tied ordering | **2** |
| Valid hits gained with actual partner cost reduction | **3** |

**241/245 = 98.37%** of the invalid-label losses are explained by inconsistent tie-breaking.

All 245 invalid losses occur in the B direction, with a genuinely valid partner. In 140 cases the partner itself also has constant visibility costs.

### 4.3 In-memory matched tie-breaking correction

I recomputed the Masked B estimate using the same ascending A-label candidate order as Joint, preserving the masked objective, received bytes, visibility tables and priors.

| Endpoint | Submitted comparison | Common tie order |
|---|---:|---:|
| Invalid exact hit difference | −245 | −4 |
| Valid exact hit difference | +5 | +3 |
| Total exact hit difference | −240 | −1 |
| S4 exact gain | −0.895289 pp | **−0.003730 pp** |
| Valid exact gain | +0.149745 pp | **+0.089847 pp** |
| Valid within-3% laser gain | +0.149745 pp | **+0.089847 pp** |
| Joint forced errors | 7,507 | 7,507 |
| Masked forced errors | 7,497 | 7,507 |
| S5 improvement | −0.013368 pp | **0.000000 pp** |

I also tested the reverse convention, giving Joint the per-direction tie ordering. It yielded the same corrected hit differences and zero forced improvement.

### 4.4 Additional control-integrity finding

Across 18,432 erased pixel pairs:

| Arm | Predicted pairs violating the received XOR syndrome |
|---|---:|
| Joint | 0 |
| Masked-Partner | 329 |
| Permuted-Partner | 515 |
| No-Parity-OwnVis | 3,665 |

The directional masked control is explicitly defined by the pilot prompt, and its two estimates need not jointly satisfy XOR. Consequently, it is a valid directional ablation under that definition, but it does not satisfy the later review's stronger requirement that every produced pair obey parity.

The min-sum discrepancy of zero verifies numerical objective equivalence. It does not establish matched tie behavior.

**Adjudication:** the reported negative S4 magnitude substantially overstates the harmful effect of partner visibility. The corrected experiment still demonstrates essentially zero useful coupling at the submitted resolution. Both S4 and S5 remain STOP.

---

## 5. Critical coverage sensitivity — genuine multiview overlap

### 5.1 Submitted denominator limitation confirmed

At 25% valid-cell coverage, only `DSC_0646` reaches the 1,024-cell eligibility requirement, even with all other cameras available.

The submitted source coverage is exactly:

```text
V0..V3 valid cells          [1142, 89, 23, 101]
V0..V3 eligible coverage    [1039,  0,  0,   0]
V4 valid cells              1238
Eligible union              1039
```

All 1,039 eligible cells rely on V0 alone. The eligible mask covers 83.93% of valid V4 cells.

This severely limits the submitted experiment's ability to characterize useful multiview coupling.

### 5.2 Sensitivity design

I evaluated four additional settings, each using all 72 forced patterns and the same codecs, visibility costs, priors, camera calibration and geometric error threshold.

| Setting | Source camera numbers, in order | V4 |
|---|---|---:|
| Submitted 25% | 647, 643, 634, 638 | 646 |
| 1%, original cameras | 647, 643, 634, 638 | 646 |
| 1%, original selection rule | 635, 634, 644, 642 | 636 |
| **1%, maximum mutual overlap** | **634, 636, 644, 645** | **635** |
| At least one pixel, original selection rule | 635, 634, 644, 642 | 636 |

For maximum mutual overlap, I exhaustively compared the \(\binom{14}{5}=2002\) five-camera subsets using summed pairwise mutual clean-depth agreement. I selected the highest-centrality camera within the winning group as V4.

No decoder outcome was used to rank these groups.

### 5.3 Coverage, S2 and S3

| Setting | Valid cells V0–V3 | Eligible by source | Union | FP accuracy | False rejection | Distinct zero-support |
|---|---|---|---:|---:|---:|---:|
| Submitted 25% | 1142, 89, 23, 101 | 1039, 0, 0, 0 | 1,039 | 92.5890% | 0.1968% | 11,041 |
| 1%, original cameras | 2829, 2640, 2829, 2573 | 2347, 324, 0, 487 | 2,363 | 88.5738% | 0.0000% | 8,150 |
| 1%, original rule | 2882, 2829, 2764, 2498 | 2375, 2233, 1735, 1814 | 2,825 | 94.3363% | 0.0851% | 937 |
| **1%, maximum overlap** | **2829, 2849, 2764, 2591** | **2499, 2517, 1845, 1667** | **2,854** | **94.1486%** | **0.0423%** | **3,020** |
| ≥1 pixel | 2957, 2934, 2874, 2630 | 2421, 2272, 1776, 1867 | 2,881 | 93.4051% | 0.0936% | 937 |

The maximum-overlap setting provides genuinely dense multiview geometry.

| Number of independently covering sources | Eligible V4 cells |
|---|---:|
| 1 | 252 |
| 2 | 848 |
| 3 | 436 |
| 4 | 1,318 |

**91.17%** of eligible V4 cells are covered by at least two sources. All four sources cover 1,318 cells.

The original-rule 1% setting independently achieves 89.95% multiple-source coverage.

### 5.4 S4 — zero-support recovery

All entries are percentages except gains, which are percentage points.

| Setting | Joint exact | Masked exact | Exact gain | Joint valid within 3% laser | Masked valid within 3% laser | Within-3% gain |
|---|---:|---:|---:|---:|---:|---:|
| Submitted 25% | 95.5870 | 96.4823 | −0.89529 | 81.7610 | 81.6113 | +0.14975 |
| 1%, original cameras | 57.4809 | 56.8968 | +0.58409 | 70.3407 | 69.9233 | +0.41738 |
| 1%, original rule | 50.3376 | 50.1125 | +0.22506 | 53.5714 | 52.4131 | +1.15830 |
| **1%, maximum overlap** | **60.6899** | **60.2428** | **+0.44719** | **70.2976** | **69.8990** | **+0.39851** |
| ≥1 pixel | 46.2116 | 45.9115 | +0.30008 | 51.7808 | 50.5023 | +1.27854 |

Every tested setting fails the required **+5.0 pp** exact-symbol gain.

The maximum-overlap run contains 4,696 zero-support occurrences, including 3,764 valid occurrences and 2,612 distinct valid locations. Its exact advantage is only 21 hits.

The common tie-order correction further gives:

| Dense setting | Corrected exact gain | Corrected valid within-3% gain |
|---|---:|---:|
| 1%, original rule | 0.00000 pp | +0.86873 pp |
| 1%, maximum overlap | +0.42589 pp | +0.55792 pp |

The failure survives restoration of multiview support and correction of the control defect.

### 5.5 S5 — forced fifth-view mechanism

| Setting | Joint forced E_geo | Masked forced E_geo | Improvement | S5 |
|---|---:|---:|---:|---|
| Submitted 25% | 10.03502% | 10.02166% | −0.01337 pp | STOP |
| 1%, original cameras | 12.93553% | 12.94846% | +0.01293 pp | PASS |
| 1%, original rule | 6.36136% | 6.38496% | +0.02360 pp | PASS |
| **1%, maximum overlap** | **6.40865%** | **6.43347%** | **+0.02482 pp** | **PASS** |
| ≥1 pixel | 7.23659% | 7.26407% | +0.02748 pp | PASS |

This is an important qualification to the original report. The S5 sign is coverage-sensitive.

Under maximum overlap, Joint produces 13,169 forced errors and Masked produces 13,220, a difference of 51 errors across 205,488 evaluations.

With matched tie-breaking, the dense maximum-overlap gain remains positive at **+0.02190 pp**.

This provides evidence for a small beneficial mechanism under denser geometry. Its magnitude remains far below the later review's 0.5 pp forced-improvement threshold.

### 5.6 S6 — decisive classical comparison

| Setting | Joint clean | Adaptive clean | Joint forced | Adaptive forced | S6 |
|---|---:|---:|---:|---:|---|
| Submitted 25% | 9.52839% | **8.95091%** | 10.03502% | **8.95091%** | STOP |
| 1%, original cameras | **12.06094%** | 14.43081% | **12.93553%** | 14.43081% | PASS |
| 1%, original rule | 6.15929% | **5.48673%** | 6.36136% | **5.48673%** | STOP |
| **1%, maximum overlap** | **6.16678%** | **5.53609%** | **6.40865%** | **5.53609%** | **STOP** |
| ≥1 pixel | 7.01145% | **6.42138%** | 7.23659% | **6.42138%** | STOP |

The strongest dense-overlap diagnostic gives:

- Adaptive clean advantage of **0.63069 pp**.
- Adaptive forced advantage of **0.87256 pp**.
- Adaptive clean errors of 158/2,854.
- Adaptive forced errors of 11,376/205,488, exactly 72 repetitions of its clean error count.

The fixed-camera 1% sensitivity is a genuine counterexample to universal adaptive dominance. Joint wins both endpoints there. However, that geometry fails S2 with only 88.5738% clean accuracy and also fails S4.

**Every tested setting that passes S2 loses S6.**

The V0-only limitation therefore does not overturn the classical-baseline conclusion.

---

## 6. Exact analytical phase boundary

### 6.1 Correct derivation

A six-bit symbol has 64 codewords. Reserving zero for invalid depth leaves 63 positive reconstruction levels and **62 logarithmic intervals**.

Let

\[
R=\frac{d_{\max}}{d_{\min}},
\qquad
h_6=\frac{\ln R}{62}.
\]

The reconstruction levels are

\[
\hat d_k=d_{\min}e^{kh_6},
\qquad k=0,\ldots,62.
\]

Nearest-log rounding satisfies

\[
-\frac{h_6}{2}
\leq \ln\frac{\hat d}{d}
\leq \frac{h_6}{2}.
\]

The larger relative-error branch is upward rounding. Hence the ideal worst-case relative rounding error is

\[
\epsilon_{6,\max}
=e^{h_6/2}-1
=R^{1/124}-1.
\]

Requiring strictly less than 3% gives

\[
R^{1/124}-1<0.03
\]

and therefore

\[
\boxed{
R<R_{\mathrm{crit}}
=1.03^{124}
=39.06752182491612
}.
\]

For an inclusive 3% bound, the corresponding condition is \(R\leq R_{\mathrm{crit}}\).

The adversarial review's \(1.03^{126}\) expression assumes 64 positive endpoint levels. The implemented codec reserves code zero, making **124** the correct exponent.

### 6.2 Measured depth ranges

| Setting | Exact observed R, displayed to 12 decimals | Log step h₆ | Worst relative rounding error |
|---|---:|---:|---:|
| Submitted 25% | 4.791748399807 | 0.025272506 | 1.271643% |
| 1%, original cameras | 10.381581743025 | 0.037742472 | 1.905042% |
| 1%, original rule | 7.114129389299 | 0.031646498 | 1.594910% |
| **1%, maximum overlap** | **2.821585584221** | **0.016730629** | **0.840040%** |
| ≥1 pixel | 7.114129389299 | 0.031646498 | 1.594910% |
| Original four sources, raw full resolution | 10.683617491340 | 0.038205024 | 1.928613% |
| Maximum-overlap sources, raw full resolution | 2.871415364082 | 0.017012985 | 0.854278% |
| All 14 raw `pipes` views, descriptive only | 28.124562598060 | 0.053816828 | 2.727371% |
| Global range 0.25–64 m | 256 | 0.089438346 | 4.573415% |

Even the descriptive full-resolution range across all 14 authorized `pipes` views remains below the corrected critical ratio.

The actual paid extrema for the maximum-overlap case are:

\[
[d_{\min},d_{\max}]
=[1.1018097400665283,\ 3.1088504791259766]\ \mathrm m.
\]

The source-only adaptive range for the submitted pilot is:

\[
[1.234635829925537,\ 5.916064262390137]\ \mathrm m.
\]

I also measured the realized maximum relative source reconstruction error. It is approximately 1.27034% for the submitted setting and 0.83972% for the maximum-overlap setting, consistent with the analytical bounds allowing for float32 arithmetic.

### 6.3 Why this is a severe classical competitor

Per stripe,

\[
4(256)(6)=6144\ \mathrm{bits}=768\ \mathrm B.
\]

Three 256-byte systematic packets contain every six-bit source symbol. Two parity packets complete the five-packet stripe.

The GF(256) MDS property guarantees exact recovery of those quantized symbols under **any two packet erasures per stripe**, assuming the required calibration is available.

The threefold calibration replication also tolerates loss of any two calibration copies.

Thus the system simultaneously achieves:

1. A bounded source-depth quantization error below the 3% evaluator threshold whenever \(R<R_{\mathrm{crit}}\).
2. Exact recovery of the quantized symbols under the specified double erasures.
3. Identical total transmitted bytes.

**Important limitation:** the quantization guarantee applies to individual in-range source depths. It does not guarantee zero fifth-view error or universal superiority after reprojection, occlusion, resampling and fusion. The fixed-camera 1% counterexample directly demonstrates that distinction.

---

## 7. Additional integrity findings

### 7.1 A later G1 requirement already fails

The adversarial review's full G1 condition also requires clean eight-bit reconstruction to increase error by at most 2 pp over full precision.

The submitted setting gives:

\[
100\frac{99-77}{1039}
=\boxed{2.117421\ \mathrm{pp}}.
\]

This exceeds the later G1 limit by 0.117421 pp.

It is an additional adverse finding. The pilot's explicitly enumerated S2 gate still passes because that gate checks clean fusion and visibility false rejection.

### 7.2 Original execution accounting

The recorded figures are internally consistent:

| Charge | Recorded CPU-s | Ceiling |
|---|---:|---:|
| Step 1 | 19.802 | 30 |
| Step 2 | 0.128 | 30 |
| Steps 3–4 | 6.167 | 120 |
| **Total** | **26.097** | **180** |

The charged total includes 19 seconds of allowance for earlier work and finalization. The code records both initial failure history and corrected results.

My independent reconstruction reproduced the initial pass's CSV digest:

```text
78e198005b5bc4f2fa0642e43d9b562acbbe5d3c34fed5f05199433c4e5f3322
```

The historical CPU measurements themselves cannot be reconstructed exactly after execution. Their scale is credible given the independently measured runtime.

### 7.3 Scope of inference

The results establish a DEV-stage failure on one physical scene under exhaustive forced interventions. The 72 erasure patterns are paired within-scene interventions. They do not constitute independent scene-level replication.

No claim of general impossibility across ETH3D, outdoor scenes or arbitrary depth ranges is warranted.

---

## 8. Final gate adjudication

| Gate | Registered requirement | Submitted result independently verified | Maximum-overlap 1% sensitivity | Final registered decision |
|---|---|---|---|---|
| **S1** | Valid assets, CPU ≤180 s | Assets verified, 26.097 s charged | Within diagnostic budget | **PASS** |
| **S2** | FP accuracy ≥90%, false rejection ≤1% | 92.5890%, 0.1968% | 94.1486%, 0.0423% | **PASS** |
| **S3** | ≥256 distinct zero-support locations | 11,041 | 3,020 | **PASS** |
| **S4** | Exact gain ≥5 pp | −0.89529 pp, corrected −0.00373 pp | +0.44719 pp, corrected +0.42589 pp | **STOP** |
| **S5** | Forced improvement >0 pp | −0.01337 pp, corrected 0 pp | +0.02482 pp | **STOP** |
| **S6** | Beat adaptive in clean or forced E_geo | Adaptive wins both | Adaptive wins both | **STOP** |

### Final ruling

**UPHOLD `KILL_STOP`.**

The audit changes the causal interpretation of the original failure in two respects.

- Most of the apparent negative zero-support effect arises from inconsistent candidate tie-breaking.
- Dense multiview overlap produces a small positive fifth-view mechanism effect.

Neither finding rescues the proposal. The corrected mechanism remains far below the required S4 improvement, and the paid adaptive competitor wins both endpoints in every tested setting satisfying the clean evaluator gate.

The review advanced only Blind-6 into the pilot. Its failure leaves no advancing candidate.

```text
R17-AUDIT: COMPLETE
PILOT_VERDICT: KILL_STOP
AUDIT_RULING: UPHOLD
REGISTERED_STOP_GATES: S4, S5, S6
STAGE_2: DENIED
ROUND_17_SURVIVORS: 0
ROUND_17: CLOSE
LOCKED_HOLDOUTS_ACCESSED: 0/17
WORKSPACE_FILES_MODIFIED: 0
GIT_OPERATIONS: 0
```

**No additional experimental allocation is justified under the registered Round 17 decision rules.**