# R36-AUDIT — Independent forensic verdict

**All three reported kill decisions reproduce numerically. None of the three experiments merits unconditional forensic acceptance under the binding review.**

The most serious finding is **uncharged, source-dependent decoder information in C1**. C2 has substantive deviations from its frozen protocol and incomplete intervention verification. C3's mathematical relaxation is sound, but I identified a reproducible tolerance-boundary bug and a violation of the common-bootstrap requirement.

I performed the audit read-only. No files were written or modified.

## 1. Per-experiment verdicts

| Experiment | Forensic verdict | Independently reproduced decision | Confidence in negative scientific conclusion |
|---|---|---|---|
| R36-C3 | **INVALID_BUG_FOUND** | `KILL_ALL_6_PRIMARY_CELLS` | High for the implemented scoring rule |
| R36-C2 | **INVALID_BUG_FOUND** | `KILL_CHALLENGER_INFEASIBLE_Q1_EXCEEDS_5PCT` | High for the evaluated challengers |
| R36-C1 | **INVALID_CONFOUND_FOUND** | `KILL_INSUFFICIENT_HIDDEN_STORAGE` | High for Stage 1. Equal-rate competitive claims compromised |

These verdicts concern compliance with the complete binding protocol. They do not imply that the numerical results were fabricated or that any challenger should advance.

**Recommendation — advance zero of three candidates. Preserve all three experiments as negative DEV evidence, with the defects explicitly documented.**

### Scope of independent verification

I inspected all eleven Python scripts, the three frozen configurations, the lock, intake manifests, decoder receipts, frozen C2 model, all four outcome CSVs, and the binding review.

I independently recomputed the available primary statistics and bootstrap distributions using separate in-memory Python calculations. I also exercised the implementations against independently constructed exhaustive and synthetic tests.

The original dataset containers, authorized private intake arrays, serialized verification packets, and query-level outcome logs are absent from this worktree. Consequently, some source-level claims cannot be independently replayed. Those limitations are reflected in the matrices below.

---

# 2. Common audit — G01–G10

## 2.1 Pre-registration verification

All three configuration SHA-256 digests match the lock and their respective intake manifests byte-for-byte.

The lock timestamp is `2026-12-28T23:05:53.197137Z`.

| Experiment | Bytes | Independently computed SHA-256 | Intake UTC | Lock lead |
|---|---:|---|---|---:|
| C3 | 2,713 | `7e1d8b8fe8899c96cccdd86e8e86ad3cdae8c6294d6d2c89d7cd6aa52ccd44fe` | 23:21:48.565964 | 955.368827 s |
| C2 | 3,293 | `c94082f1d3870c5e5095a163b731a8eff580b097c74a86e55915c82739a59921` | 23:15:38.537812 | 585.340675 s |
| C1 | 3,393 | `4159450f1bcb7705d3a618edaecc0e49519bd8c864e6afc69de1788771ca1a63` | 23:24:29.285831 | 1,116.088694 s |

**The requested digest and timestamp-ordering checks PASS.**

There is nevertheless a significant provenance limitation. Section 2.2, BINDING G2, requires a committed machine-readable configuration before data access. At audit time, HEAD was `81c1a7e7a`, and all R36 experiment directories, configurations and the lock were untracked. I found no corresponding registration commit in available Git history.

Furthermore, `intake_utc` is assigned at the end of each intake script. Its ordering establishes that the lock predates the recorded intake completion. It cannot independently establish that the lock predates the first dataset access.

## 2.2 Mechanical common matrix

`FAIL` indicates either an observed violation or insufficient evidence for a mandatory assertion. I distinguish those cases in the findings.

| ID | C3 | C2 | C1 | Finding |
|---|---|---|---|---|
| G01 | PASS_WITH_NOTE | PASS_WITH_NOTE | PASS_WITH_NOTE | Exact lock matches and timestamp ordering. BINDING G2 commit requirement unmet. |
| G02 | PASS_WITH_NOTE | PASS_WITH_NOTE | PASS_WITH_NOTE | Manifest identities consistent. Original containers unavailable. Only C3 enforces an expected digest. |
| G03 | PASS_WITH_NOTE | PASS | PASS_WITH_NOTE | DEV identities verified. All three C2 split digests independently reconstructed. |
| G04 | FAIL | FAIL | FAIL | No independent experimental-access log. Intake code supports isolation, but zero access cannot be certified. |
| G05 | FAIL | FAIL | FAIL | No pre-DEV implementation digest lock. C2 frozen-model digest itself verifies. |
| G06 | PASS_WITH_NOTE | PASS_WITH_NOTE | FAIL | C3 exempt from serialization. C2 sampled replay succeeds. C1 includes uncharged active area. |
| G07 | PASS_WITH_NOTE | PASS_WITH_NOTE | PASS_WITH_NOTE | Deterministic implementation seeds available, with incomplete frozen randomization details and missing workload manifests. |
| G08 | FAIL | PASS | PASS | C3 uses separate resamples across cells. C1 and C2 primary paired bootstrap reproduced. |
| G09 | FAIL | FAIL | FAIL | Primary CSV aggregates reproduce. Mandatory subsidiary aggregates and raw invariants lack sufficient retained records. |
| G10 | PASS_WITH_NOTE | PASS_WITH_NOTE | PASS_WITH_NOTE | Reported numerical thresholds match configurations. Several required implementation details and competitors remain missing. |

The review explicitly states that failure to incorporate binding modifications suspends authorization. The common control deficiencies therefore matter even when a numerical kill is compelling.

## 2.3 Exact numerical discrepancies

All comparisons below use independent calculations on the stored CSV precision.

| Experiment | Maximum absolute discrepancy | Field producing maximum |
|---|---:|---|
| C3, requested primary statistics | **2.0665857289325906 × 10⁻⁹** | Retrieval, k=18, M₃ upper bound |
| C3, all additionally reconstructable statistics | **4.2525007959426375 × 10⁻⁹** | Uniform, k=18, M₁ share |
| C3, greedy diagnostic summary | **0** | All reported panel aggregates |
| C2, codec means and Q₁ LCBs | **3.5483134312730424 × 10⁻¹⁰** | CT-PRUNE5-24 Q₁ LCB |
| C2, including structural statistics | **2.2130052457214333 × 10⁻⁸** | H_LE, bits |
| C2, including rounded percentage-point fields | **3.843333333719556 × 10⁻⁵ pp** | Δ_D |
| C1, NMAE means | **1.1635750991195737 × 10⁻⁹** | 8,192-bit EVENT near-saddle |
| C1, including gains and bootstrap bounds | **2.080123366887676 × 10⁻⁶** | 8,192-bit G_B LCB |

The discrepancies are consistent with CSV and JSON rounding. **I found no material aggregate transcription or bootstrap arithmetic error.** This statement covers the reconstructable statistics only.

---

# 3. R36-C3 — MassBank assignment-market screen

**Verdict — `INVALID_BUG_FOUND`**

**Decision — retain the six-cell kill.**

## 3.1 Independent primary recomputation

I verified 3,600 outcome rows, exactly 600 unique chemical group IDs, 600 distinct accessions, identical source populations across all six cells, and a minimum of 38 peaks.

The DEV group and accession manifest hashes reproduce. The diagnostic panel also reproduces exactly from the registered hash salt.

For each cell I independently calculated

\[
\widehat\Delta=\operatorname{mean}_g(\mathrm{t0\_gap}_g),
\qquad
M_{\ge3}=\frac{\sum_g \mathrm{t0\_m3p}_g}
{\sum_g \mathrm{t0\_F}_g}.
\]

I reconstructed 10,000 group-bootstrap replicates, taking the 500th and 9,500th sorted values.

### All six primary cells at 0.02 Da

| Workload | k | Δmax | Gap LCB | Gap UCB | M₃ share | M₃ LCB | M₃ UCB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 8 | 0.000145611 | 0.000075650 | 0.000239129 | 0.983832% | 0.113552% | 2.103816% |
| Uniform | 18 | 0.000320195 | 0.000162105 | 0.000560383 | 1.335949% | 0.377904% | 2.570515% |
| Uniform | 38 | 0.000459637 | 0.000265501 | 0.000759150 | 1.499505% | 0.573451% | 2.729746% |
| Retrieval | 8 | 0.000424913 | 0.000206083 | 0.000778271 | 1.030046% | 0.259419% | 2.021270% |
| Retrieval | 18 | 0.000708728 | 0.000416206 | 0.001183187 | 1.831684% | 0.876109% | 3.035291% |
| Retrieval | 38 | 0.000970315 | 0.000580344 | 0.001606686 | 2.338917% | 1.364565% | 3.580989% |

### Assignment scores and dilution

| Workload | k | Mean T₀ U | Mean T₀ F | Mean intensity F | Zero-score queries | M₂ share |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 8 | 0.03683409 | 0.03668848 | 0.03476358 | 44.7083% | 1.4085% |
| Uniform | 18 | 0.03934050 | 0.03902030 | 0.03779871 | 30.4922% | 2.1396% |
| Uniform | 38 | 0.04075722 | 0.04029758 | 0.03977046 | 21.7969% | 3.6531% |
| Retrieval | 8 | 0.04426324 | 0.04383833 | 0.04090537 | 37.6417% | 2.8329% |
| Retrieval | 18 | 0.04738750 | 0.04667877 | 0.04491421 | 24.1417% | 4.6455% |
| Retrieval | 38 | 0.04912831 | 0.04815800 | 0.04747407 | 17.6417% | 6.0186% |

Both registered gates fail in **every** primary cell.

- Maximum point-estimate gap reaches only 9.70% of the required 0.010.
- Maximum reported gap UCB reaches only 16.07% of that threshold.
- Maximum M₃ point estimate is 2.3389%, below 5%.
- Maximum M₃ UCB is 3.5810%, also below 5%.

The implementation's decision precedence records `KILL_BY_RELAXED_BOUND`. Every cell independently also fails the component-structure gate.

### Raw invariants

| Check | Independent result |
|---|---:|
| Minimum stored source-average U−F | 0 |
| Maximum absolute stored U−F−gap discrepancy | 1.00000000219 × 10⁻⁸ |
| Maximum stored component reconstruction discrepancy | 1.00000000225 × 10⁻⁸ |
| Source population mismatches | 0 |
| Nonmonotone stored T₀ F across increasing k | 0 |
| Zero-edge versus zero-score fraction mismatches | 0 |

The reported query-level minimum of −2.22 × 10⁻¹⁶ and component reconstruction maximum of 4.44 × 10⁻¹⁶ cannot be independently recovered from eight-decimal source averages.

## 3.2 Greedy diagnostic panel

All 300 diagnostic rows reproduce the registered 50-group panel.

| Workload | k | T₀ F | Intensity F | Greedy F | Mean greedy−T₀ | Maximum gain | Wins/ties/losses |
|---|---:|---:|---:|---:|---:|---:|---|
| Uniform | 8 | 0.03113110 | 0.02952187 | 0.03061772 | −0.00051338 | 0.00048151 | 10/10/30 |
| Uniform | 18 | 0.03363626 | 0.03271030 | 0.03330324 | −0.00033302 | 0.00027617 | 8/4/38 |
| Uniform | 38 | 0.03502940 | 0.03459385 | 0.03487031 | −0.00015909 | 0.00037375 | 8/16/26 |
| Retrieval | 8 | 0.04252385 | 0.03940611 | 0.04096096 | −0.00156289 | 0.00196944 | 7/6/37 |
| Retrieval | 18 | 0.04578616 | 0.04453031 | 0.04442370 | −0.00136246 | 0.00028509 | 7/3/40 |
| Retrieval | 38 | 0.04765173 | 0.04713424 | 0.04662147 | −0.00103026 | 0.00013203 | 4/22/24 |

Greedy loses on average in all six cells. Individual improvements exist. The evidence supports poor average performance for the implemented diagnostic heuristic.

## 3.3 C3 mechanical checklist

| ID | Result | Independent finding |
|---|---|---|
| C3-01 | PASS_WITH_NOTE | Union-find, canonical grouping and hash representative selection implemented. Chemical provenance screening incomplete. |
| C3-02 | PASS_WITH_NOTE | 512 LIB and 600 DEV reported. DEV population independently verified. |
| C3-03 | PASS | All 600 DEV sources have at least 38 stored peaks. |
| C3-04 | PASS_WITH_NOTE | Unique top-k indices enforced by implementation. Selected indices absent from artifacts. |
| C3-05 | PASS | L2 normalization precedes source selection and reference masking. |
| C3-06 | PASS_WITH_NOTE | Set-based direct/shifted deduplication correct. Inclusive-edge boundary defect found. |
| C3-07 | PASS_WITH_NOTE | Component assignment independently tested. Original query totals unavailable. |
| C3-08 | PASS | Analytical row expectations and canonical top-k optimization mathematically correct for the implemented graph. |
| C3-09 | PASS_WITH_NOTE | Nonnegative stored source gaps and query-level assertions. Individual real queries unavailable. |
| C3-10 | FAIL | Actual 64-reference and 20-nearest lists cannot be independently regenerated without library records. |
| C3-11 | PASS | Zero-match queries remain in the denominators. |
| C3-12 | PASS | Weighted matching-score mass ratio reproduced. |
| C3-13 | PASS | All six cells contain exactly 600 sources. |
| C3-14 | FAIL | Both numerical advancement requirements fail in all six cells. |
| C3-15 | PASS | The experiment is a peak-count pre-screen. No serialized-rate result established. |

## 3.4 C3 code defects and methodological qualifications

### C3-A — Reproducible inclusive-tolerance bug

**Severity — implementation defect, real-data frequency unknown.**

`run_c3_prescreen.py:36–71` implements shifted compatibility by rearranging the registered expression into an interval search.

The two expressions are mathematically equivalent but differ at floating-point boundaries. I reproduced the following counterexample.

| Variable | Value |
|---|---:|
| Source peak | 100.0004 |
| Source precursor | 333.123 |
| Reference peak | 69.1085 |
| Reference precursor | 302.2111 |
| Registered shifted distance evaluated directly | 0.01999999999998181 |
| Sweep's computed upper endpoint | 69.10849999999999 |
| Returned adjacency | Empty |

The registered floating-point expression accepts the edge. `build_compat_adj` drops it.

A direct-edge example is `100.0003` versus `100.0203`, whose decimal difference is exactly 0.0200.

Four-decimal mass consolidation increases the relevance of boundary cases. The original spectra are unavailable to measure affected real edges or quantify the resulting score changes.

This is a genuine defect in exact conformance. It does not invalidate the relaxation inequality on the graph actually constructed.

### C3-B — Bootstrap pairing violation

**Severity — binding statistical protocol deviation.**

`run_c3_prescreen.py:509–515` appends tolerance, workload and k to the bootstrap seed.

As a result, the six cells use six different group-resampling matrices. Within-cell gap and component calculations remain paired, but cross-cell pairing required by G4 is lost.

I independently reran all six bootstrap calculations using one common matrix generated from the registered base salt.

| Workload | k | Shared-resample gap UCB | Shared-resample M₃ UCB |
|---|---:|---:|---:|
| Uniform | 8 | 0.000239037 | 2.11298% |
| Uniform | 18 | 0.000561261 | 2.58636% |
| Uniform | 38 | 0.000754667 | 2.71321% |
| Retrieval | 8 | 0.000773195 | 2.02267% |
| Retrieval | 18 | 0.001177180 | 3.07872% |
| Retrieval | 38 | 0.001608024 | 3.58004% |

The kill decision remains unchanged.

The JSON field names containing `95_boot_ci` are also imprecise. The 500th and 9,500th order statistics form a central approximately 90% interval, or two separate one-sided 95% bounds.

### C3-C — Relaxation and matching implementation

I independently tested 1,426 masked small-graph cases against brute-force matching and explicit mask expectations.

| Test | Maximum discrepancy |
|---|---:|
| Relaxed U | 0 |
| Exact F | 1.11 × 10⁻¹⁶ |
| Component masses | 1.11 × 10⁻¹⁶ |
| Component reconstruction | 1.11 × 10⁻¹⁶ |

The following implementation choices are correct.

- Reference-side Bernoulli masking.
- Full-spectrum normalization before selection.
- Sorting compatible weights in descending order for analytical expectation.
- Geometrically decreasing availability coefficients.
- Canonical tie-breaking for T₀.
- Bipartite connected-component decomposition.
- Dummy unmatched columns in the assignment matrix.
- Equal source weighting and within-source reference averaging.

The bound

\[
\max_{|T|=k}\mathbb E F_Q(T)-\mathbb E F_Q(T_0)
\le\mathbb E[U_Q(T_0)-F_Q(T_0)]
\]

is valid under the declared fixed-weight, query-independent selector class.

Its empirical estimate remains conditional on the particular 512-spectrum library and realized workload support. The Uniform optimizer uses each source's sampled 64 references. No repeated-library inference was performed.

### C3-D — Greedy baseline is restricted

`run_c3_prescreen.py:434–484` restricts the greedy candidate pool to the top 64 relaxed rows, subject to further eligibility handling. Sixteen of the fifty diagnostic sources contain more than 64 peaks.

The implementation uses separate training masks, which avoids direct evaluation-mask leakage. However, the candidate cap and diagnostic training-mask salt are absent from the frozen configuration.

The correct description is **restricted-candidate greedy exact-assignment evaluation on a 50-source panel**. Exhaustive greedy search across every source peak was not demonstrated.

### C3-E — Intake and reporting limitations

- `intake_c3_massbank.py:43–53` uses substring license screening. For example, the implementation accepts `CC BY NC 4.0` because the forbidden spelling is incomplete.
- Experimental provenance is inferred principally through MS2 metadata.
- Full InChIKey validation checks format.
- Four-decimal consolidation changes peak masses, including singleton bins. Report processed masses at registered precision.
- Charge-state and repeated-precursor distributions required by the review are incomplete.
- The 377 non-library groups containing only 32–37 peaks all enter the reserved split. This published screening count reveals a holdout eligibility characteristic and deserves disclosure under the strict custody rule.
- Raw sensitivity outcomes, precursor-distance vectors and adduct-stratified outcomes are absent from the CSV.

An additional scientific caution is important. At Retrieval k=38, the maximum individual source-average gap reaches **0.19469432**, despite the small population average. The study cannot exclude opportunity for specialized subpopulations.

---

# 4. R36-C2 — Fluvius Cartesian-tree challenge

**Verdict — `INVALID_BUG_FOUND`**

**Decision — retain challenger infeasibility.**

## 4.1 Split custody and registration

I reconstructed the canonical meter identifiers `1…1300`, applied the registered SHA-256 ordering and obtained exact matches for all three manifest digests.

| Partition | Meters | Blocks | Manifest digest prefix |
|---|---:|---:|---|
| TRAIN_FIT | 260 | 31,460 | `b61353e4aad0564c` |
| DEV_EVAL | 390 | 47,190 | `40e16f07301dd7e1` |
| SEALED_HOLDOUT | 650 | Reserved | `ecce8fa71b69a5c1` |

All 390 CSV meter IDs match the predicted DEV order exactly. Every meter has 121 valid blocks.

Both Fluvius registration rows exist in `DATASETS.csv`. The registered URLs and identifiers agree with the intake records. The registry itself is an uncommitted change, with a modification time after experiment completion.

The intake reads all 1,300 measurement columns to perform duplicate detection, then exports only TRAIN and DEV arrays. That behavior is compatible with the review's isolated-intake exception. Claims of zero holdout bytes parsed would be false.

I found no source code path that uses sealed meter readings in model fitting or DEV scoring.

## 4.2 All 18 codec outcomes independently recomputed

All entries below are percentages. Lower is better, including the hard-stratum error.

| Codec | e₂ pair | e₁ range | e₁ LCB | Real Q₂ | Hard Q₂ |
|---|---:|---:|---:|---:|---:|
| CT-UNIF-OPPPRE | 39.7118 | 0 | 0 | 16.3590 | 49.9542 |
| CT-UNIF-RANDLE | 23.5594 | 0 | 0 | 7.4261 | 23.5397 |
| CT-COND | 17.8691 | 0 | 0 | 6.4685 | 20.5746 |
| **CT-ADAPT** | **17.7774** | **0** | **0** | **6.4185** | **20.4492** |
| CT-PRUNE5-24 | 21.1969 | 1.1814 | 1.1708 | 7.6259 | 26.8313 |
| CT-PRUNE4-20 | 20.3411 | 0.7991 | 0.7919 | 7.4749 | 25.8826 |
| CT-PRUNE3-15 | 19.6105 | 0.4587 | 0.4545 | 7.4184 | 25.2943 |
| CT-PRUNE2-8 | 19.0772 | 0.1822 | 0.1802 | 7.4781 | 25.2640 |
| REPLAY-SCALAR | 28.2581 | 41.2000 | 40.6515 | 40.5360 | 45.6315 |
| REPLAY-DCT | 34.1875 | 44.0852 | 43.4957 | 43.2364 | 52.0605 |
| REPLAY-PCA | 33.6311 | 45.4906 | 44.9000 | 45.0514 | 52.8322 |
| PRIOR-0BIT | 36.8210 | 86.3786 | 86.0689 | 90.9110 | 87.7742 |
| 4BAND-16-24-CANON | 10.6340 | 67.3739 | 67.1190 | 74.5586 | 66.2097 |
| 4BAND-16-24-TRAIN | 10.6950 | 68.2183 | 67.9979 | 75.4813 | 67.0486 |
| 4BAND-OPT-CANON | 11.0660 | 66.0409 | 65.7747 | 73.6739 | 65.2489 |
| 4BAND-OPT-TRAIN | 10.8940 | 68.1233 | 67.8523 | 75.4406 | 66.7908 |
| **TOPHEAVY-7BAND-CANON** | **12.9418** | **13.7555** | **13.4987** | **11.3860** | **18.0030** |
| TOPHEAVY-7BAND-TRAIN | 12.0283 | 14.1504 | 13.9048 | 11.5816 | 18.1797 |

### Exact integer reconstruction

Because every DEV meter contains exactly 121 blocks of 2,556 comparisons, the rounded per-meter e₁ and e₂ values uniquely determine their integer error counts.

I recovered those counts independently.

| Quantity | Recovered count |
|---|---:|
| Total comparisons per codec | 120,617,640 |
| Challenger pair errors | 15,610,078 |
| Challenger Q₁ errors | 16,591,583 |
| CT-ADAPT pair errors | 21,442,634 |
| CT-PRUNE2-8 pair errors | 23,010,499 |

After integer recovery, the maximum e₁ mean discrepancy falls to **6.66 × 10⁻¹⁶**, the e₂ discrepancy to **3.33 × 10⁻¹⁶**, and the Q₁ bootstrap LCB discrepancy to **3.89 × 10⁻¹⁶**.

That is strong evidence of internally consistent aggregation.

## 4.3 Structural diagnostics

| Statistic | Independent result |
|---|---:|
| D(T) | 0.7956298764 |
| H_LE | 201.8701026692 bits |
| H_window | 0.3277599076 |
| Mean CT-ADAPT refinement bits | 4.0181818182 |
| Equal-value pair fraction | 2.69390282% |
| Constant-block fraction | 0% |
| Zero-reading fraction | 9.75250759% |

I independently recomputed the reference expectations by recurrence.

- Uniform Catalan D(T) = **0.6546123214**
- Random-permutation D(T) = **0.8350241462**

The observed source structure lies between the two references.

## 4.4 Primary gates and paired bootstrap

The frozen challenger is `TOPHEAVY-7BAND-CANON`.

| Gate | Independent result | Requirement | Result |
|---|---:|---:|---|
| Frame | 152 bits | 152 bits | PASS |
| Challenger Q₁ | 13.75551951% | ≤5% | **FAIL** |
| Challenger Q₁ LCB | 13.49871959% | Diagnostic | Clearly infeasible |
| Δ_E | +4.83557463 pp | ≥3 pp | PASS |
| Δ_E one-sided LCB | +4.70847382 pp | >0 | PASS |
| Δ_D | +6.13543840 pp | ≥1 pp | PASS |
| Δ_D one-sided LCB | +5.95551695 pp | >0 | PASS |
| Conservative Δ_D | +6.13543840 pp | Sensitivity | Same winner |

The strongest evaluated exact-Q₁ competitor was CT-ADAPT. The strongest feasible evaluated direct competitor was CT-PRUNE2-8.

Both remained the respective winners in **all 10,000 primary bootstrap replicates**, after recalculating the eligible envelopes within each replicate.

The challenger exceeds the Q₁ constraint by **8.7555 percentage points**. Only 2 of 390 meters individually achieve the 5% constraint.

The positive ranking advantages cannot rescue this challenger.

## 4.5 C2 mechanical checklist

| ID | Result | Independent finding |
|---|---|---|
| C2-01 | PASS_WITH_NOTE | All split digests reproduce. Household linkage and full timestamp regularity remain unverified. |
| C2-02 | PASS | 121 × 72 + 48 = 8,760. All DEV meters have 121 valid blocks. |
| C2-03 | PASS_WITH_NOTE | Exact serialized layout verified. Public calendar and randomization dependencies require disclosure. |
| C2-04 | PASS | Exact-tree construction, zero aggregate Q₁ errors, and independent codec tests agree. |
| C2-05 | PASS_WITH_NOTE | Injective allocation is valid. Implemented r_T differs from the locked formula. |
| C2-06 | PASS | All registered band cardinalities independently confirmed. |
| C2-07 | PASS | Exact 110-bit tree plus 24 refinement bits. |
| C2-08 | PASS | Independent recurrence gives worst-case 120. Logged observed maximum 89 requires block logs for replay. |
| C2-09 | PASS | Both 2,556-outcome evaluators independently verified. |
| C2-10 | PASS_WITH_NOTE | Overall Q₂ denominator correct. Hard-stratum interpretation differs from one reading of the review. |
| C2-11 | FAIL | Intervention subsampled, reversal counts discarded, tied validity inadequately defined. |
| C2-12 | PASS_WITH_NOTE | Selection code uses TRAIN only, but evaluates a previously unspecified 13-block subset and preloads DEV. |
| C2-13 | FAIL | 13.7555% exceeds 5%. |
| C2-14 | PASS | +4.8356 pp with +4.7085 pp LCB. |
| C2-15 | PASS_WITH_NOTE | +6.1354 pp with +5.9555 pp LCB against implemented D family. Mandatory hybrid absent. |
| C2-16 | FAIL | Calendar analysis uses 27-day chunks, unequal final chunk weighting and approximate quarters. |

## 4.6 C2 implementation and methodology defects

### C2-A — Frame packing passes

`codecs_c2.py:60–77` correctly constructs

\[
((\text{block index}\ll11)\ll134)\;|\;\text{payload}.
\]

The resulting message is exactly 19 big-endian bytes with 11 reserved zero bits.

I independently exercised 360 synthetic codec encodings and decodings covering all 18 methods, including constant, increasing, decreasing, tied and distinct blocks.

The nonzero-rate methods respected the 152-bit contract. PRIOR-0BIT produced an empty frame.

The frozen model also matches its reported digest.

- SHA-256 `fe38a935eedc3f9776bfc5f0c0a7a31dfc4aa40a3d26d7e9120bd3a744cd0a0f`
- Size 139,454 bytes
- Amortized joint-model overhead 23.64128 bits per DEV block
- Frame plus amortized joint deployment 175.64128 bits per block

The 152-bit description must explicitly condition on a preinstalled shared decoder.

The random CT controls additionally receive a seed derived from meter ID and block index. This is permissible as reproducible public randomization only if the shared identifier and seed convention are declared available.

### C2-B — CT-ADAPT is injective, but violates the exact locked allocation formula

`codecs_c2.py:448–541` implements a recursive exact integer partition.

At every subtree, each split receives its mandatory Catalan base allocation plus a nonnegative integer surplus. Adjacent cumulative-floor differences telescope to the available surplus. Recursion preserves disjoint intervals and reserves at least one slot for each remaining shape.

Therefore,

\[
r_T\ge1,\qquad \sum_T r_T=2^{134}.
\]

I exhaustively checked the interval partitions for 2,055 tree shapes through n=8 and tested interval endpoints for 100 additional n=72 inputs.

**The injectivity checks passed.**

However, the registered formula specifies

\[
r_T=1+\left\lfloor(2^{134}-C_{72})p_{\mathrm{model}}(T)\right\rfloor.
\]

The implemented sequential cumulative rounding produces different allocations.

For a strictly increasing 72-value input, using the frozen model, I obtained

| Allocation | Slots |
|---|---:|
| Registered whole-tree floor formula | 1 |
| Implemented recursive partition | 2 |

Forty-six of my 100 synthetic n=72 cases differed from the literal registered formula.

This is a demonstrable implementation deviation. There is no evidence of payload overrun or a broken inverse.

The model also uses shrinkage toward uniform split probabilities. A separately evaluated pure random-permutation allocation fallback is absent.

### C2-C — CT-PRUNE competitor strength is asymmetric

**This fairness concern is confirmed.**

The relevant paths are:

- `run_c2_challenge.py:222–231`
- `decode_verify_c2.py:70–79`
- `codecs_c2.py:615–622`

All four CT-PRUNE variants use `cal_weights`, augmented with fixed structural heuristics:

\[
s_u=w_{\mathrm{hour}}+w_{\mathrm{weekday}}
+0.05\log(1+\mathrm{span}_u)-0.05\,\mathrm{depth}_u.
\]

They do **not** use `ct_cond_weights`. The `is_kept` argument is unused.

CT-COND and CT-ADAPT receive a fitted 36-feature conditional ranking model. PRUNE receives a weaker calendar model with manually chosen structural adjustments.

The constrained comparison mechanism itself is valid. Selection uses decoder-reproducible unresolved pairs, and the maintained transitive closure preserves ancestor relations.

Independent recurrence results are:

| Stop size | Tree bits | Refinement bits | Worst unresolved Q₁ intervals |
|---:|---:|---:|---:|
| 2 | 126 | 8 | 24 |
| 3 | 119 | 15 | 54 |
| 4 | 114 | 20 | 85 |
| 5 | 110 | 24 | 120 |

For stop size five,

\[
B(72)=1148023103560376177708685339245640.
\]

The 4.69484% worst-case feasibility guarantee is valid.

**The experiment establishes performance against these particular PRUNE implementations.** It leaves open the strength of a separately trained partial-tree conditional decoder.

### C2-D — Missing mandatory Kendall hybrid

The survivor dossier and BINDING C2.3 explicitly require `KENDALL-HYBRID`.

It is absent from the frozen direct family, encoder, decoder, and results.

The TOPHEAVY band partition does not establish an optimized constrained Kendall-distortion codec. The reported Δ_D therefore applies to the implemented direct family only.

This omission weakens any claim of comprehensive direct-codec superiority.

### C2-E — Calendar sensitivity contains two concrete errors

`run_c2_challenge.py:696–714` specifies:

```python
chunk_size = 9
```

Nine 72-hour blocks equal **27 days**. The frozen configuration specifies 28 days.

Moreover, the resulting 14 calendar chunks contain thirteen nine-block chunks and one four-block chunk. The code averages chunk means equally.

Each block in the short final chunk consequently receives **2.25 times** the weight of a regular-chunk block in the calendar resampling estimand.

`intake_c2_fluvius.py:159` assigns quarters using `b // 30`. This shifts the June 30 and September 28 block starts into the following nominal quarters.

Other issues include:

- No complete sequential-hour timestamp validation.
- Fallback calendar generation assumes an arbitrary weekday origin.
- Only five methods participate in the seasonal refits.
- Block-level arrays needed to reproduce calendar-bootstrap results were discarded.

The reported two-way LCBs of 4.5940 and 5.8887 pp cannot be certified as the registered 28-day sensitivity analysis.

### C2-F — Exact Q₂ and H_window

The overall `eval_exact_real_q2` and `eval_exact_h_window` implementations are correct for their implemented definitions.

I independently exhaustively enumerated every pair of ranking permutations for n=3,4,5 and all 1,088,430 single-hole queries for three additional n=72 cases. The overall Q₂ counts, implemented hard counts, pairs, Q₁ and H_window all matched.

There is an important interpretation issue.

`codecs_c2.py:832–837` defines the hard stratum using the maximum of the **entire 72-hour block**. The review refers to the excluded gap containing the full-range maximum, which can instead mean the maximum of the particular enclosing interval `[l,r]`.

These predicates differ. In one independent n=72 test, they selected respectively 227,205 and 363,794 queries.

The code also averages conditional hard error separately within valid blocks and omits blocks with zero hard queries.

The reported 18.00% result must therefore be described exactly as **error conditional on exclusion of the entire 72-hour block maximum, averaged across eligible blocks within meters**.

### C2-G — Intervention verification fails the binding evidence standard

`run_c2_challenge.py:459–483` evaluates interventions only when `bi % 6 == 0`.

| Diagnostic | Reported count |
|---|---:|
| Total DEV blocks | 47,190 |
| Intervention blocks | 8,190 |
| Coverage | 17.36% |
| Distinct-value blocks | 263 |
| Distinct structural invariants valid | 263 |
| Tied blocks | 7,927 |
| Tied structural invariants valid | 350 |
| Tied structural failures | 7,577 |
| Tied structural success rate | **4.4153%** |

The reported tied reversal fraction of 98.9171% averages both structurally valid and invalid interventions.

More seriously, the `valid` flag checks multiset, tree and Q₁ preservation but never requires the realized reversal count to equal the theoretical count.

I constructed a 72-element tied example ending in `(2,3,2)`. It passed all three structural conditions while achieving **zero of one possible theoretical reversals**.

The per-block `rev_cnt` and `theo_incomp` values are computed and subsequently discarded.

Claims that the tied intervention was almost completely successful are unjustified.

### C2-H — Challenger selection and custody

Training parameter estimation uses full TRAIN_FIT data. Challenger selection uses `::10`, producing only 13 blocks per meter, or **3,380 of 31,460 TRAIN blocks**.

This subsampling policy is absent from the frozen configuration.

DEV arrays are loaded before model fitting and challenger selection, although inspection shows no use of DEV readings in those computations. The fitting procedure receives the common calendar from the DEV archive.

The implementation supports a claim of TRAIN-based fitting and selection. It cannot establish independently enforced pre-DEV custody.

The duplicate detector checks six-decimal rounded complete-channel identity. Household linkage and effectively replicated nonidentical channels remain unverified. Generalization claims must refer to recorded meters.

---

# 5. R36-C1 — ETOPO storage challenge

**Verdict — `INVALID_CONFOUND_FOUND`**

**Decision — retain the independently supported insufficient-hidden-storage kill. Withdraw strict equal-rate acceptance.**

## 5.1 Independent Stage-1 recomputation

| Quantity | Recomputed value |
|---|---:|
| DEV tiles | 40 |
| Informative tiles | 40 |
| Dry tiles | 0 |
| Entirely positive tiles | 38 |
| Sum W_g | 38,058,580,484.72923 |
| Sum D_g | 486,777,931.680798 |
| Mean H_g, recomputed from D_g/W_g | **1.8250875174%** |
| Pooled D/V | **1.2790228261%** |
| H_g 10th percentile | 0.20415165% |
| H_g median | 1.31061555% |
| H_g 90th percentile | 4.47768348% |
| Maximum H_g | 6.45061629% |
| Tiles individually reaching 10% | **0/40** |
| Maximum stored knockout distance difference | **0** |

Additional independent tile-bootstrap diagnostics give a mean-H upper bound of approximately 2.252% and a pooled-H upper bound of approximately 1.629%.

Stage 1 fails by a very large margin. The decoder accounting defect below cannot explain this failure, because Stage 1 uses reference terrain quantities before codec evaluation.

## 5.2 All seven codecs at both budgets

Values are independently recomputed mean tile NMAE, expressed as percentages.

### 4,096 bits

| Codec | Original | Knockout | Near-saddle | All-positive |
|---|---:|---:|---:|---:|
| PROP | 5.883082 | 6.139131 | 8.444226 | 5.835928 |
| COMP-FIXED | 12.027489 | 11.114994 | 21.671470 | 12.115007 |
| **COMP-EVENT** | **1.726865** | 2.107611 | **1.319290** | **1.758000** |
| COMP-ADAPT | 2.123483 | **1.995841** | 1.758774 | 2.092469 |
| DEM-DCT | 2.869770 | 2.711459 | 3.342318 | 2.528610 |
| DEM-HAAR | 3.706267 | 3.240768 | 3.778909 | 3.212366 |
| ACT-ONLY | 5.043634 | 6.139131 | 7.293909 | 4.982079 |

### 8,192 bits

| Codec | Original | Knockout | Near-saddle | All-positive |
|---|---:|---:|---:|---:|
| PROP | 0.764443 | 0.805089 | 1.474457 | 0.752721 |
| COMP-FIXED | 4.238553 | 3.873027 | 6.374184 | 4.281106 |
| **COMP-EVENT** | **0.448669** | **0.549949** | **0.411150** | **0.460618** |
| COMP-ADAPT | 0.773229 | 0.722567 | 1.006773 | 0.730833 |
| DEM-DCT | 2.164072 | 1.926527 | 2.381803 | 2.017376 |
| DEM-HAAR | 2.389728 | 2.035331 | 2.763226 | 1.770344 |
| ACT-ONLY | 1.642713 | 0.805089 | 2.213006 | 1.683369 |

## 5.3 Competitive and mechanism gates

I recomputed the best envelope inside every bootstrap replicate using the registered five competitors.

| Statistic | 4,096 bits | 8,192 bits |
|---|---:|---:|
| Original winning baseline | EVENT | EVENT |
| P_B | 0.0588308225 | 0.0076444313 |
| C_B | 0.0172686525 | 0.0044866895 |
| G_B | **−240.679868%** | **−70.380216%** |
| G_B 95% LCB | **−391.845890%** | **−204.711045%** |
| I_B original | −0.0415621700 | −0.0031577418 |
| I′_B fixed-baseline knockout | −0.0403152075 | −0.0025514043 |
| Reoptimized knockout baseline | ADAPT | EVENT |
| Reoptimized knockout advantage | −0.0414329075 | −0.0025514043 |
| PROP advantage over ACT-ONLY | −0.0083944813 | +0.0087826980 |
| Knockout gain removal | Undefined | Undefined |

Bootstrap envelope winner frequencies independently reproduce a meaningful distinction.

| Budget | EVENT | ADAPT | DEM-DCT |
|---|---:|---:|---:|
| 4,096 | 8,567 | 1,422 | 11 |
| 8,192 | 9,772 | 228 | 0 |

The envelope is correctly recalculated at the population-mean level within each replicate.

Since \(I_B<0\) at both budgets, the knockout attenuation ratio is undefined. The JSON correctly records `null`. It would be incorrect to report zero-percent or 100-percent removal.

## 5.4 C1 mechanical checklist

| ID | Result | Independent finding |
|---|---|---|
| C1-01 | PASS | All DEV coordinates, lattice alignment, cyclic separation and manifest digest verified. |
| C1-02 | PASS_WITH_NOTE | Correct eligibility implementation. Original raster unavailable for independent source replay. |
| C1-03 | PASS | 40 informative buffered tiles. |
| C1-04 | PASS_WITH_NOTE | Correct 32 × 4 generation code. Full numeric query manifests absent. |
| C1-05 | PASS_WITH_NOTE | Identity asserted in the exact evaluator and independently tested. Real per-query records absent. |
| C1-06 | PASS | Exact 4,081 / 8,048-bit cores verified. |
| C1-07 | FAIL | Physical frame lengths correct. Complete decoder-input accounting fails due to active-area side information. |
| C1-08 | PASS_WITH_NOTE | EVENT participates in the envelope, with an implementation deviation from the registered event-area semantics. |
| C1-09 | PASS_WITH_NOTE | All 40 stored distance differences equal zero. Original distance arrays unavailable. |
| C1-10 | PASS_WITH_NOTE | Code reuses identical query objects and original denominators. No independently retained full manifests. |
| C1-11 | FAIL | Mean 1.8251%, pooled 1.2790%. |
| C1-12 | FAIL | Negative gains and negative LCBs at both rates. |
| C1-13 | FAIL | PROP loses to ACT-ONLY at 4,096 bits. |
| C1-14 | FAIL | Neither budget has positive original incremental gain. |

## 5.5 Critical C1 defect — uncharged source-dependent active area

**Severity — fatal to strict equal-rate acceptance.**

This is the strongest concrete confound in the audit.

The source computes

```python
"total_active_area": float(area_flat[act_flat].sum())
```

in `codecs_c1.py:227`.

The runner passes this source-derived quantity into the decoder at `run_c1_challenge.py:144,160,165,173`, and includes it in the separate-process verification packets at line 184.

`decode_verify_c1.py:23–34,68–70` supplies the value to five codec implementations.

The following distinction is essential.

- Individual spherical row areas are public geometry.
- Total area of the **positive connected active component** depends on the original elevation raster and its mask.

The latter cannot generally be derived from tile coordinates.

The affected decoders use it to reconstruct volume and slope scales:

| Codec | Relevant decoding lines in `codecs_c1.py` |
|---|---|
| COMP-FIXED | 497–498 |
| COMP-EVENT | 709–725 |
| COMP-ADAPT | 875–878 |
| PROP | 1039–1050 |
| ACT-ONLY | Same as PROP |
| DEM-DCT / HAAR | Do not use the supplied active-area scalar |

### Independent numerical demonstration

I generated an eligible masked synthetic terrain and reran decoding with identical frame bytes and identical queries, changing only the external active-area argument.

The ratio of the true active area to public full-tile area was 0.96184893.

| Codec | Prediction ratio after substituting public full area |
|---|---:|
| PROP | 1.03966431 |
| FIXED | 1.03966431 |
| EVENT | 1.03966431 |
| ADAPT | 1.03966431 |
| ACT-ONLY | 1.03966431 |
| DEM-DCT | 1.00000000 |
| DEM-HAAR | 1.00000000 |

The dependence is real and directional.

Two original DEV tiles have nonpositive cells:

- `ETOPO2022_60s_r08392_c06448`
- `ETOPO2022_60s_r03432_c13640`

Both lie outside the first ten tiles selected for subprocess verification.

Consequently, **the subprocess verification sample contains zero mixed-mask tiles**.

The decoder receipt establishes prediction parity for the sampled messages under supplied auxiliary inputs. It does not establish self-contained equal-rate decoding of the full DEV population.

## 5.6 Geophysical and knockout correctness

### TIFF Predictor=3

`intake_c1_etopo.py:28–34` correctly implements bytewise cumulative reconstruction followed by significance-plane unshuffle and big-endian float interpretation for the assumed single-sample floating-point format.

I independently generated a 256 × 256 float32 test tile, applied the forward byte-plane differencing procedure, compressed it, and confirmed exact reconstruction.

The reader does not explicitly enforce all predictor, compression, sample-layout and georegistration tags. The actual original TIFF remains unavailable for independent comparison against another decoder.

### Spatial lattice and areas

I independently verified:

- 30 × 87 candidate lattice geometry.
- Minimum observed DEV axis separation of 120 pixels.
- Cyclic end-to-start lattice gap of 144 pixels.
- DEV coordinate and identifier consistency.
- Nearest-neighbor distances of 372.4261, 969.4834 and 3,078.5291 km for minimum, median and maximum.
- Spherical area formula and its integrated tile-area identity.

The area formula is correct for the assumed pixel-area registration.

The runner advertises a geographic-block sensitivity analysis but does not implement one.

As an additional, explicitly post hoc audit diagnostic, I partitioned DEV tile centers into 30° × 30° geographic cells and performed leave-one-occupied-cell-out calculations across 22 occupied cells.

Mean H ranged from **1.637% to 1.942%** and pooled H from **1.152% to 1.423%**. The Stage-1 conclusion remained unchanged.

### Kruskal minimax and physical identity

The union-find implementation uses four-neighbor edge weights \(\max(z_u,z_v)\). Its minimax decomposition is correct.

I independently computed shortest bottleneck paths from all 64 inlets on a masked synthetic terrain. All **1,007,616** source-to-active-cell distances agreed exactly with the implementation.

The same test confirmed exact knockout invariance. Across 128 independent synthetic queries, the maximum absolute volume-identity discrepancy was approximately \(1.08\times10^{-7}\), consistent with floating-point summation.

The original implementation correctly uses one all-inlet \(c_x\) field and preserves original query stages and denominators during knockout.

## 5.7 Codec-specific findings

### COMP-FIXED — core accounting passes

| Field | 4,096 | 8,192 |
|---|---:|---:|
| Prüfer | 372 | 372 |
| Birth/merge indices | 381 | 508 |
| Volumes | 3,328 | 7,168 |
| Core | **4,081** | **8,048** |
| Grid metadata | 15 | 15 |
| Padding | 0 | 129 |

The implementation correctly deduplicates components before aggregate interpolation.

The external active-area defect remains applicable.

### COMP-EVENT — incorrect description of stored slopes

`codecs_c1.py:648–687` computes slopes predominantly through finite differences between event endpoints, and midpoint finite differences at the higher budget.

This differs from the review's requirement to store actual active area immediately after each birth or merge.

Evaluating the next endpoint at the merge itself can incorporate the newly joined component. Consequently, the stored secant slope can include a merger-induced storage jump.

Additionally, the decoder does not enforce global monotonicity across transitions between reconstructed nodes or midpoint segments.

I found actual downward prediction jumps in an independently constructed eligible terrain. At 4,096 bits, one tested inlet experienced a decrease exceeding 29,600 native volume units across an event boundary.

The exact core lengths nevertheless pass:

- 4,096 bits = 4,087 logical bits + 9 padding bits.
- 8,192 bits = 8,151 logical bits + 41 padding bits.

This implementation should be described as an **event-indexed component-volume codec with quantized secant slopes**.

### COMP-ADAPT — weaker implementation and uncovered failure path

The implementation pools vanished components and charges quantile grid positions correctly.

However, it uses equal-width quantization of absolute stage volumes. It does not implement the advertised monotone delta coding or a strong node-specific allocation optimizer.

More seriously, `codecs_c1.py:811–815` can abort on an otherwise eligible terrain.

I constructed an entirely positive, connected 128 × 128 terrain with isolated low inlet basins and qualifying relief. Encoding at 4,096 bits produced:

```text
Too many surviving entries (585) for 2322 bits!
```

No fallback is supplied.

This failure was not observed in the completed forty-tile table. It disproves a general zero-overflow guarantee.

### PROP and ACT-ONLY

PROP uses 12/13-bit heights, charged tier selectors, a charged volume-scale ratio and deterministic uniformly spaced knot locations.

I verified its logical lengths as 4,086 and 8,173 bits, leaving 10 and 19 bits of padding respectively.

There is no explicit separate hidden-storage jump stream or general post-merge curve pooling. Its adaptive allocation is a restricted tier-selection heuristic.

ACT-ONLY genuinely invokes PROP encoding on the transformed terrain and transformed hydrology. The stored knockout PROP and ACT-ONLY errors coincide across all forty tiles at both rates, as expected.

The side-information defect still applies to both.

### DEM-DCT and DEM-HAAR

Positive findings include:

- Actual zlib compressed sizes counted.
- Charged 16-byte headers.
- Charged coefficient support parameters and quantization step.
- Deterministic fallback.
- Fixed physical frame lengths.
- Decoder-reconstructed validity masks.
- Exact flood-fill replay on decoded terrain.
- Independently tested Haar forward/inverse round-trip error of approximately \(5.12\times10^{-13}\).

Their strength is limited by restricted coefficient supports, a small parameter grid, single-step quantization, terrain-MSE optimization and absence of a competitive residual-coding search.

The downsampled representation is an emergency fallback. It is not a fully optimized alternative competitor.

No JPEG2000, LERC, optimized terrain-specific codec or comparable production DEM compressor was evaluated. Those external families were not mandatory named competitors in the lock, but their absence sharply limits any superiority claim.

---

# 6. Independent decoder evidence

| Experiment | Recorded subprocess verification | Mismatches | Audit interpretation |
|---|---|---:|---|
| C1 | 140 bundles, 2,240 predictions | 0 | Sampled parity with external active area supplied |
| C2 | 1,080 frames | 0 | Sampled parity using the shared decoder implementation and model |
| C3 | Exempt | — | No serialized codec authorized |

For C1 the subprocess receives only the first ten tiles, original-terrain frames, and first sixteen queries. Those sixteen queries all use singleton inlet subsets because of the query-generation order.

For C2 the subprocess receives the first thirty meters and blocks 0 and 60, across all eighteen methods. This includes sixty empty PRIOR messages.

Both subprocesses import the same underlying decoder code used during evaluation. Expected predictions or ranks are included in the packet files for comparison, but the decoding functions themselves do not consume those expected outputs.

These are useful separate-process parity receipts. They provide weaker evidence than independent decoder implementations or exhaustive retained-message replays.

---

# 7. Exploratory secondary findings

## 7.1 C1 — EVENT versus DEM replay

The numerical headline is genuine for the recorded forty-tile outputs.

I independently computed relative reductions as

\[
1-\frac{\overline E_{\mathrm{EVENT}}}
{\overline E_{\mathrm{DEM}}}.
\]

| Budget | Comparator | All 40 tiles | All-positive 38 tiles | EVENT wins across 40 |
|---|---|---:|---:|---:|
| 4,096 | DEM-DCT | 39.8256% | 30.4756% | 25 |
| 4,096 | DEM-HAAR | 53.4069% | 45.2740% | 31 |
| 8,192 | DEM-DCT | 79.2674% | 77.1675% | 37 |
| 8,192 | DEM-HAAR | 81.2251% | 73.9815% | 35 |

The two mixed-mask tiles materially influence the headline. They account for approximately 35.95% of the aggregate EVENT–DCT error difference at 4,096 bits and 35.90% of the EVENT–HAAR difference at 8,192 bits.

The all-positive comparison is more defensible because the active area is deterministically recoverable from public geometry in that stratum.

I additionally calculated exploratory paired tile-bootstrap bounds on the 38 all-positive tiles.

| Budget | Comparator | Relative gain | One-sided 95% LCB |
|---|---|---:|---:|
| 4,096 | DCT | 30.48% | 7.19% |
| 4,096 | HAAR | 45.27% | 26.07% |
| 8,192 | DCT | 77.17% | 65.60% |
| 8,192 | HAAR | 73.98% | 58.55% |

These are audit-added exploratory calculations without multiple-comparison adjustment.

**Justified claim:** the implemented event-indexed representation is a promising task-specific approximation on this DEV workload, with smaller measured NMAE than the two evaluated transform replays.

**Unjustified claims:**

- Strict equal-rate superiority across all forty tiles.
- General superiority over DEM compression.
- Superiority over JPEG2000 or LERC.
- Proof that event-area encoding is optimal.
- Physical flood-prediction or subsurface hydrology validation.
- A successful R36 challenger or confirmatory discovery.

The original challenger is PROP, and EVENT is a competing baseline introduced during adversarial review.

## 7.2 C2 — Pairwise accuracy versus actual single-hole queries

The strongest exploratory result in the round is the discrepancy between pairwise ranking error and the actual query workload.

| Method | Pair error | Q₁ error | Real Q₂ error | Block-maximum-excluded Q₂ |
|---|---:|---:|---:|---:|
| CT-ADAPT | 17.7774% | 0% | 6.4185% | 20.4492% |
| 4BAND-16-24-CANON | 10.6340% | 67.3739% | 74.5586% | 66.2097% |
| TOPHEAVY-7BAND-CANON | 12.9418% | 13.7555% | 11.3860% | 18.0030% |

I additionally calculated paired meter-bootstrap contrasts from the raw CSV.

| Exploratory contrast | Difference | One-sided 95% lower bound | Favorable meters |
|---|---:|---:|---:|
| CT-ADAPT over 4BAND-CANON, real Q₂ | 68.1401 pp | 67.8972 pp | 390/390 |
| CT-ADAPT over TOPHEAVY, real Q₂ | 4.9675 pp | 4.7607 pp | 388/390 |
| TOPHEAVY over CT-ADAPT, implemented hard Q₂ | 2.4462 pp | 2.2002 pp | 317/390 |

These comparisons have substantial descriptive support.

The interpretation is nevertheless conditional on the particular source population, shared observation year, trained parameters, implemented ranking decoders and query weighting.

The 4BAND result is especially informative because the orientation bit is optimized for pairwise error. The experiment demonstrates how good pairwise ranking accuracy can coexist with extremely poor preservation of range maxima under this implementation.

The hard-stratum advantage is interesting, but TOPHEAVY still violates Q₁ feasibility and loses on overall single-hole error.

No general theorem about ranking codecs, distribution-free superiority, or practical constrained Pareto optimality follows.

---

# 8. Binding wording for the two Chinese reports

The following language is appropriate for both `R36_summary_zh.md` and `ADVISOR_REPORT_R33_R36_zh.md`.

## 8.1 Required round-level disclosure

> **R36 三项真实数据 CPU 挑战均未达到预设晋级条件，晋级数为 0/3。独立审计从逐单位 CSV 复算确认了三项负向门控结果，同时发现预注册存证、部分实现一致性、完整解码计费及辅助诊断留档方面的缺陷。因此本轮结果保留为 DEV 阶段负向证据，三项实验均暂不具备完整预注册合规验收资格。未进行独立留出集确认。**

Do not describe the round as “三项实验全部通过独立法证审计” or “全部严格按预注册执行”.

## 8.2 C3 approved wording

> 在固定的 512 组 MassBank 参考库、600 个 DEV 化学分组、预处理后的峰质量与全谱归一化强度、固定查询支持集及参考峰独立可用率 0.70 条件下，六个 0.02 Da 主筛选单元的平均松弛差为 0.000146–0.000970，三源及以上连通分量的匹配得分占比为 0.98%–2.34%，均未达到 0.010 和 5% 的预设阈值。使用统一化学分组 bootstrap 重算后，最大单侧上界分别约为 0.001608 和 3.58%，筛选结论保持不变。审计发现质量容差边界浮点比较及跨单元重采样配对问题，原始谱图级影响尚未完成复核。本结果仅支持当前固定表示与查询无关峰子集选择类下的负向预筛选结论。

Prohibit claims of universal impossibility, independent-library generalization, arbitrary selector upper bounds, or validated 256/512/1,024-bit transmission performance.

## 8.3 C2 approved wording

> 在 Fluvius 2022 年 390 个 DEV 记录电表的 47,190 个完整 72 小时块上，冻结候选 TOPHEAVY-7BAND-CANON 的成对排序误差为 12.94%，相对已实现的精确树与可行直接编码对照分别改善 4.84 和 6.14 个百分点，但连续区间最大值查询误差达 13.76%，超过 5% 约束，故候选淘汰。探索性结果显示，CT-ADAPT 的实际单缺口查询误差为 6.42%，4BAND-16-24-CANON 为 74.56%；在缺口覆盖整个 72 小时块全局最大值的条件子集上，TOPHEAVY 的误差为 18.00%，低于 CT-ADAPT 的 20.45%。上述结果依赖已共享的训练解码参数及当前查询定义。CT-PRUNE 使用较弱的日历权重与固定结构启发式，且干预验证、日历敏感性和部分预注册竞争方案尚不完整。

Prohibit claims that TOPHEAVY passed the primary challenge, that 98.92% of tied interventions succeeded, that the full 28-day sensitivity was validated, or that every competitive direct permutation codec was defeated.

## 8.4 C1 approved wording

> 在 40 个经空间缓冲筛选的 ETOPO 2022 地表高程 DEV 图块上，隐藏储量占比的图块均值为 1.83%，汇总占比为 1.28%，均远低于 10% 的预设阈值，原始 PROP 假设在本工作负载下淘汰。探索性比较中，事件索引组件体积编码 COMP-EVENT 的记录 NMAE 相对本次实现的 DCT/Haar 地形回放降低 39.8%–81.2%。审计发现组件类解码器使用了未计费的真实有效区域总面积，影响含非正高程单元的图块，因此该全样本比较不能作为严格等比特优势证据。在 38 个全正高程图块的次级分析中，相对降幅仍为 30.5%–77.2%。该发现仅适用于当前实现、地表高程数据及查询分布，尚未与更强地形压缩器或独立留出区域进行确认。

Prohibit claims of general-purpose DEM superiority, hydrological deployment validity, strict full-sample equal-rate acceptance, or discovery of a winning PROP mechanism.

---

# 9. Final disposition for the ninth advisor report

| Research direction | Disposition | Evidence worth retaining |
|---|---|---|
| C3 assignment-market selection | **KILL current broad challenge** | Small measured relaxation opportunity under the fixed scoring and library conditions |
| C2 approximate ranking challenger | **KILL current constrained challenger** | Strong empirical divergence between pairwise ranking quality and actual query preservation |
| C1 hidden-storage PROP | **KILL current hypothesis** | Low hidden-storage contribution across all 40 DEV tiles |
| C1 event-indexed storage representation | Exploratory observation only | Consistent advantage over the two evaluated replay implementations, including all-positive sensitivity |
| C2 TOPHEAVY hard-stratum behavior | Exploratory observation only | Conditional ranking advantage when the block maximum is excluded |

**Final audit conclusion:** Numerical reproduction is strong. The three negative decisions should stand. The round should be recorded as **0/3 advancement, with unresolved protocol defects and two exploratory observations**.

No sealed-holdout evaluation, source modification, artifact modification, commit or push was performed.