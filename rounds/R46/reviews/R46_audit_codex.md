# R46-AUDIT — Independent forensic scientific audit

**Instance C · `semcom-research-lead` · 29 December 2026**

## 1. Executive adjudication

**The R45 fixed-temperature implementation bug has been repaired successfully. The R47 confirmation release remains blocked.**

The independent numerical reconstruction supports the corrected R46-C1 CALIB findings. It also establishes that the original R28 primary policy gate fails on CALIB and that the full three-component mechanism remains unconfirmed.

The auxiliary VAR results are numerically reproducible, although the AWGN comparison contains a material pairing discrepancy and several interpretive errors.

| Audit target | Binding verdict |
|---|---|
| R46-C1 CALIB remediation | **`PASS_WITH_AMENDMENTS`** |
| R46-V0 CPU codebook geometry | **`PASS_WITH_AMENDMENTS`** |
| R47 ALOI-CONFIRM pre-unseal release | **`NO-GO`** |

The R47 proposal substantially improves upon R45's proposed registration. However, it does not preserve the complete original R28 protocol, leaves some consequential decision rules undefined, and lacks an independently qualified executable confirmation implementation.

**Keep ALOI-CONFIRM sealed.**

---

## 2. Audit independence and execution boundaries

I conducted the numerical reconstruction exclusively with the designated frozen Python 3.10.12 runtime, NumPy 2.2.6, single-thread numerical libraries, disabled bytecode generation and disabled GPU visibility.

| Restriction | Compliance |
|---|---|
| File modifications | Zero |
| Git operations | Zero |
| GPU inference or allocation | Zero |
| Imports of the three prohibited implementations | Zero |
| ALOI-CONFIRM data access | Zero |
| Confirmation manifest access | Zero |

The audited implementations were inspected as source text. All numerical algorithms used for independent verification were implemented separately in memory.

I examined the applicable historical R28 registration, S2 amendment, R28 and R32 independent audits, R45 audit and amendments, current queue, R46 artifacts and permitted private numerical evidence.

Where raw evidence was absent, I distinguish arithmetic reproduction from independent verification of the original physical execution.

---

# Part I — R46-C1 remediation

## 3. Artifact integrity

### 3.1 SHA-256 ledger

**PASS — 15/15 files.**

Every listed byte length and SHA-256 digest matched independently.

| Artifact category | Verified |
|---|---:|
| Runner and supervisor | 2/2 |
| Lossless per-object NPZs | 2/2 |
| Numerical CSVs | 4/4 |
| Gate and summary JSONs | 2/2 |
| Failed charge, receipts and monitor | 3/3 |
| Report and R47 registration | 2/2 |
| **Total** | **15/15** |

Independent ledger SHA-256:

```text
21c9baf1a2ebf5c89a80e8546356db641108dcf7c23e06c4fca8602dc5db4881
```

Audited R47 registration SHA-256:

```text
96bf0aa103e82099a28aae4a8b8937ddb38c0154f5f09a6a9903cabec2031880
```

The external open-audit log is absent from the 15-entry ledger itself. Its digest is independently verified through the final supervisor receipt.

All six private raw-score and trace digests also matched `r46_summary.json`.

### 3.2 Supervisor receipt chains

**PASS — both four-entry chains.**

I independently reconstructed each canonical JSON digest after excluding `entry_sha256`, checked sequence numbering, attempt identity, monotonic ordering and every preceding-hash reference.

| Attempt | Chain | Final receipt SHA-256 |
|---|---:|---|
| 0 | 4/4 | `2340e2c56d071b10aa3b9cf2bf2c2a917a07e88a9df658cbb7f482a277d0f2b8` |
| 1 | 4/4 | `da676e11fc7d4bd44f4ed9196f8b9a82daa6e3eb06e396657985261ff67bd8cf` |

Attempt 0's archived receipt-file digest also matches `failed_compute_charge.json`.

The official launch receipt correctly binds the current runner, supervisor, compiled interposer and CALIB manifest.

| Launch-bound artifact | Independently verified SHA-256 |
|---|---|
| `run_r46_c1.py` | `ca205a6e8c9d3373bc9696a1a2edccb8224e2b562753f86a4ad53811cd2ff815` |
| `supervisor_r46_c1.py` | `c5aad5c73faeb64d5496f770d5545b0084a3939a3e42f971c55dd6cbab40903c` |
| `open_audit.so` | `d74ccf6940b3d8fac4cd64439ac7e1b5c64286b46494f26ec3adf6697ed200d8` |
| CALIB manifest | `ca5fcbf25a73fb752c3d750d58b1cdbca5f449b308b87a49d4ae441b0c9bb331` |

I additionally verified the production model checkpoint and cached clean-gallery feature digests against their source constants.

**Custody qualification.** The hash chains establish internal consistency and tamper evidence. They cannot independently prove historical immutability without an external commitment. In particular, `supervisor_r46_c1.py:145–152` removes existing receipt and monitoring paths when starting a new attempt.

The archived Attempt 0 originals do not include its historical runner, supervisor or external open log. Their receipt digests survive, but those particular historical bytes cannot be independently rehashed.

---

## 4. GPU lifecycle, monitoring and data custody

### 4.1 Host-PID handshake

**PASS.**

| Measurement | Attempt 0 | Attempt 1 |
|---|---:|---:|
| Matched host PID | 68613 | 454636 |
| Candidate present before launch | No | No |
| Spike snapshot | 1,182 MiB | 1,182 MiB |
| Released snapshot | 414 MiB | 414 MiB |
| Verified decrease | 768 MiB | 768 MiB |
| Present in post-exit snapshot | No | No |

Both candidates were the unique additional processes in the recorded snapshots. The three pre-existing processes and their recorded memory values were unchanged in the post-exit snapshots.

For Attempt 1, the spike was recorded at 88.375314 seconds, release at 88.983185 seconds and model loading completion at 93.61 seconds.

The allocation in `run_r46_c1.py:187–202` is exactly 768 MiB. The recorded 1,182 MiB includes the initial CUDA footprint.

The earlier R45 deficiency concerning the missing raw post-exit snapshot is repaired.

### 4.2 Complete external-monitor reconstruction

I parsed every JSONL record and independently checked timestamps, host identity, sample classifications and peak memory.

| Measurement | Attempt 0 | Attempt 1 |
|---|---:|---:|
| Total records | 1,472 | 1,397 |
| Positive | 1,470 | 1,397 |
| Zero | 0 | 0 |
| UNKNOWN | 2 | 0 |
| Maximum observed memory | 5,878 MiB | 5,878 MiB |
| Maximum valid-sample completion gap | 5.0075 s | 2.7326 s |
| First query start | 46.4778 s | 88.9873 s |
| Last query completion | 901.5087 s | 888.1313 s |

Attempt 0's reported 5.0076-second maximum agrees with the archived rounded timestamps to within their precision. Both UNKNOWN entries contain explicit three-second timeout errors.

Attempt 1's average completion-to-completion interval is approximately 0.5724 seconds. Its maximum conservative adjacent query-bracket span is 2.8191 seconds.

**Official monitoring verdict — PASS for sampled external monitoring.**

The following qualifications remain important.

- Official startup before approximately 88.99 seconds lacks periodic PID-specific measurements.
- The supervisor uses a 0.5-second sleep between queries. Actual sampling intervals include query execution time.
- The supervisor source actually permits a 10-second gap and an eight-second timeout. Its introductory comment still describes a five-second gap.
- PID acceptance tests a decrease of at least 500 MiB. The observed decrease was exactly 768 MiB.

There is no observed memory breach. Continuous hardware-level peak certification remains unavailable.

### 4.3 Complete external open-audit reconstruction

**PASS for recorded accesses.**

| Check | Independent result |
|---|---:|
| Total logged lines | 7,250 |
| `open64` | 7,249 |
| `fopen64` | 1 |
| CALIB PNG opens | 7,200 |
| Distinct CALIB PNG paths | 7,200 |
| Duplicate PNG opens | 0 |
| Missing manifest paths | 0 |
| Unexpected PNG paths | 0 |
| Other logged accesses | 50 |
| `CONFIRM` lines | 0 |
| `DENIED` lines | 0 |
| `BLOCKED` lines | 0 |

The PNG sequence matches the entire permitted CALIB manifest **in exact manifest order**.

The manifest declares 186,728,992 total image bytes. The production source reads each file into a byte buffer, checks its length and SHA-256, then decodes that same buffer.

The official open log SHA-256 is:

```text
894cd901ff2bb05808cb87fb125fadb938cfaf4789d8f707cd628f33876e1965
```

The official monitor SHA-256 is:

```text
a506f1014b1ffcfd584a85c79cf011fa6432e211b46a93ae9c078736b6c81795
```

Both agree with the completion receipt.

**Residual limitation.** The historical `open_audit.c:34–60` interposer selectively logs matching path substrings. For example, the cached R32 CLS file and private score-export names are absent from the logged opens despite their use.

The evidence supports zero observed forbidden access, the stated mount-isolation design and exact single-read CALIB coverage. A universal proof of every filesystem access exceeds this instrumentation.

---

## 5. Compute accounting and prospective authorization

### 5.1 Failed Attempt 0

The archived child output records completion of all fifteen level-seed GPU passes.

The fatal traceback identifies:

```text
eval_norm_policy_boot
AssertionError: Non-positive u1 in bootstrap
```

The independent reconstruction below confirms that the relevant ineligible-level bootstrap denominators genuinely become nonpositive.

Attempt 0 was therefore correctly retained as a failed, charged execution. Its numerical products must remain superseded.

### 5.2 Independent charge reconciliation

| Charge | Supervisor seconds | GPU-minutes |
|---|---:|---:|
| Attempt 0 | 902.601554 | 15.043359 |
| Attempt 1 | 889.187261 | 14.819788 |
| **R46-C1 combined** | **1,791.788815** | **29.863147** |
| R46-V0 | CPU-only | 0 |
| R46-AUDIT | CPU-only | 0 |

Attempt 1's child-reported 14.7321 minutes are contained within the supervisor charge.

| Authorization | Actual | Result |
|---|---:|---|
| Attempt 0 receipt cap, 25.0 min | 15.043359 | PASS |
| Attempt 1 queue cap, 20.0 min | 14.819788 | PASS |
| Attempt 1 wall cap, 1,200 s | 889.187261 | PASS |
| Combined queue cap, 36.0 min | 29.863147 | PASS |
| External memory cap, 16,384 MiB | 5,878 MiB observed | PASS |

`QUEUE.json:6985–6999` contains the prospective 20-minute and 36-minute limits. Its filesystem modification time precedes the official launch by approximately 21 seconds.

The queue does not cryptographically bind its own historical version into the launch receipt. The start receipt contains a textual authorization description instead.

### 5.3 Cumulative budget

The itemized pre-R46 queue charges sum to 149.3828 GPU-minutes.

\[
149.3828+29.8631469167=179.2459469167
\]

\[
\boxed{2.9874324486/6.00\ \text{GPU-hours}}
\]

Remaining budget is approximately **3.012568 GPU-hours**, or **50.21%**.

The reported `2.9875` results from intermediate rounding. The independently reconstructed value rounds directly to `2.9874` at four decimal places. This is immaterial to resource compliance.

**Administrative amendment required.** The inspected `QUEUE.json` still records `gpu_hours_used=2.4898`, lists R46-C1 as `in_progress`, and omits both R46 attempts from its cumulative breakdown.

The R45 overrun remains a historical violation, correctly disclosed in its amendment. The new R46 authorization resolves prospective R46 accounting without retroactively curing R45.

---

## 6. P0 fixed-temperature repair

### 6.1 Complete invariant reconstruction

**PASS — original R45 bug repaired.**

I independently loaded all 370 float64 arrays across the two NPZs and checked their finiteness.

For the four base receivers, both calibration modes were compared across every optical level, spacing, seed, physical object and split.

| Invariant | Comparisons | Maximum absolute difference |
|---|---:|---:|
| Singleton utility equality | 108,000 | **0.000e+00** |
| Accuracy equality, all eight masks | 288,000 | **0.000e+00** |
| INT8 singleton utility equality | Complete stored coverage | 0 |
| INT8 accuracy equality | Complete stored coverage | 0 |
| Fixed-temperature 0_D utility idempotence | Complete stored coverage | \(8.882\times10^{-16}\) |
| Fixed-temperature 0_D normalized \(\kappa_3=1\) | All base receivers | \(7.772\times10^{-16}\) |

`run_r46_c1.py:740–780` applies precisely the repaired definitions:

\[
\beta_{\mathrm{fixed}}=(b_1,b_1,b_1),
\qquad
\beta_{\mathrm{subset}}=(b_1,b_2,b_3).
\]

The alternative pooling receivers retain their separate outer-temperature convention. Their maximum stored singleton discrepancy is only \(8.28\times10^{-14}\).

### 6.2 Independent raw-score beta refitting

**PASS — all 60 requested fits.**

All five original L2 calibration score bundles matched their registered SHA-256 digests.

I independently reconstructed the labels and fitted each temperature by solving the derivative of multiclass negative log-likelihood with SciPy `brentq` over \([10^{-4},100]\).

The raw archive stores shared-pose singleton scores once. The independently reconstructed wrong-pose and independent-pose singleton fits use those common singleton scores.

Each cell below lists \((b_1,b_2,b_3)\).

| Seed | Feature averaging | Common pose | Wrong pose | Independent pose |
|---|---|---|---|---|
| 2401 | 19.03552, 20.06037, 20.37769 | 15.80872, 21.25289, 23.24518 | 15.80872, 19.14525, 21.30035 | 15.80872, 17.21426, 17.69383 |
| 2402 | 18.93488, 19.94287, 20.26034 | 15.74174, 21.11574, 23.13259 | 15.74174, 19.02913, 21.17887 | 15.74174, 17.11476, 17.58878 |
| 2403 | 18.83777, 19.82227, 20.11585 | 15.65966, 21.00707, 22.96938 | 15.65966, 18.98258, 21.09306 | 15.65966, 17.05794, 17.53977 |
| 2404 | 18.94977, 20.03769, 20.36302 | 15.78551, 21.23514, 23.24404 | 15.78551, 19.13843, 21.28674 | 15.78551, 17.21054, 17.69683 |
| 2405 | 18.95826, 19.95715, 20.26753 | 15.78983, 21.15320, 23.11756 | 15.78983, 19.12858, 21.26109 | 15.78983, 17.18392, 17.65865 |

The comparisons used unrounded float64 values.

| Comparison | Maximum absolute error |
|---|---:|
| Fitted beta | \(1.066\times10^{-14}\) |
| Underlying singleton beta | \(3.553\times10^{-15}\) |
| Recorded gradient | \(3.158\times10^{-17}\) |
| Gradient evaluated at published beta | \(2.541\times10^{-17}\) |
| Calibration NLL | \(8.882\times10^{-16}\) |
| Independent stationarity residual | \(2.345\times10^{-15}\) |

All requested roots are interior.

### 6.3 Raw-score utility and accuracy verification

I extended the requested one-seed verification to **all five seeds**, all four base receivers, both temperature rules and all seven nonempty masks.

\[
u(S)=\log100+\beta s_y-\log\sum_j e^{\beta s_j}.
\]

Acc1 was independently reconstructed using fractional credit among exactly tied maximal scores.

| Quantity | Comparisons | Maximum error |
|---|---:|---:|
| Per-object CALIB utility | 28,000 | \(1.776\times10^{-15}\) |
| Per-object CALIB accuracy | 28,000 | \(1.110\times10^{-16}\) |

These residuals are consistent with CPU/GPU floating-point reduction differences.

### 6.4 Confirmed beta-reporting errors

**Amendment required at `REPORT.md:29,35,121`.**

The beta CSV contains **870 rows**, comprising:

| Record type | Rows |
|---|---:|
| Base subset-temperature fits | 540 |
| Base fixed-temperature singleton records | 180 |
| Alternative subset-temperature fits | 90 |
| Alternative fixed outer-gamma records | 30 |
| INT8 subset-temperature fits | 30 |
| **Total** | **870** |

There are 840 records marked `INTERIOR_CONVERGED` and 30 marked `FIXED_OUTER_GAMMA_1`. The 180 base fixed-temperature records repeat the corresponding fitted singleton results.

The report's assertion that the CSV contains 840 rows is incorrect.

The reported maximum interior gradient of \(2.337\times10^{-15}\) applies to the four base receivers. The actual maximum across all interior CSV records is:

\[
\boxed{7.073847680456109\times10^{-14}}
\]

It occurs for L2, seed 2402, `late_probability`, subset size two.

This remains safely within \(10^{-8}\). All 870 recorded NLLs reconcile with their corresponding per-object calibration utilities to within \(8.882\times10^{-16}\).

---

## 7. Independent R28 Amendment S2 reconstruction

**PASS — L2 is uniquely eligible.**

| Level | Correct counts out of 7,200 by seed | Total out of 36,000 | Acc1 | Eligible |
|---|---|---:|---:|---|
| L2 | 1193, 1227, 1188, 1170, 1194 | **5972** | 0.165888889 | **YES** |
| L3 | 406, 411, 411, 415, 429 | 2072 | 0.057555556 | No |
| M1 | 171, 175, 169, 164, 176 | 855 | 0.023750000 | No |

The singleton masks agree exactly. The stored accuracies recover integer effective counts within floating-point precision.

The amended reference and limits are correctly applied:

\[
a_{\rm ref}=\frac{6007}{36000},\qquad
a_{\rm eligible}\in
\left[\frac{3307}{36000},\frac{8707}{36000}\right].
\]

L2 differs from the reference by \(35/36000\).

The R45 operating-point conclusion survives independently.

---

## 8. Full independent policy-table reconstruction

### 8.1 Exact history enumeration

I independently enumerated all 245,157 length-16 eight-cell histograms using multiset combinations.

The E/O probabilities were reconstructed as

\[
P_E=\frac{(11,1,1,3,1,3,3,9)}{32},
\]

\[
P_O=\frac{(9,3,3,1,3,1,1,11)}{32}.
\]

Both regimes have singleton marginals \(0.5\) and pairwise marginals \(0.375\).

| Exact aggregation | Number of states |
|---|---:|
| Full multinomial histograms | 245,157 |
| Distinct Six-Stat vectors | 194,769 |
| Full likelihood-ratio classes | 289 |
| \(D=N_1-N_2\) states | 33 |

I independently calculated the conditional-shuffle distribution by conditioning the equal-prior mixture on the complete Six-Stat vector.

The Rep-5 majority-error probability at crossover 0.20 is 0.05792. I included the subsequent Bayes decision on the received feedback bit.

### 8.2 Bootstrap

The reconstruction used 20,000 coupled physical-object draws and PCG64 seed 20261229, with linear percentile interpolation.

The independently generated R28-compatible little-endian int32 bootstrap index matrix has SHA-256:

```text
5b8c66920d5ba0503a6b1c04814c78c467d3adc54354a6aa3a8fe6a22e79dfba
```

The R46 default integer draw sequence agrees with the R28 explicit int32 sequence.

### 8.3 All 270 rows

**PASS — 270/270 rows, 10,800/10,800 fields within tolerance after matching the stated reduction order.**

This includes all three pairs, optical levels, calibration rules, receiver choices, weights, action values, intervals, confidence limits, noninferiority margins, feedback gains, oracle diagnostics and crossing classifications.

| Field | Maximum independent discrepancy |
|---|---:|
| Six−Static | \(4.441\times10^{-16}\) |
| D confidence endpoint | \(3.644\times10^{-16}\) |
| D noninferiority confidence endpoint | \(3.574\times10^{-16}\) |
| Rep-5 gain | \(3.331\times10^{-16}\) |
| Normalized Full−Six | \(5.000\times10^{-16}\) |
| \(\rho^*\) | \(2.998\times10^{-15}\) |
| D/Full | \(2.427\times10^{-13}\) |

All final categorical fields match exactly.

### 8.4 Reduction-order sensitivity discovered

A mathematically equivalent initial reconstruction exposed two reproducibility weaknesses.

1. Averaging calibration seeds and objects jointly changes **20 `is_cal_opt_pair` labels** at L3. For the affected common-pose and hybrid configurations, the original ordered reduction produces a `110` versus `011` difference of approximately \(-2.776\times10^{-17}\).
2. Computing small policy gains directly before division produced a \(5.31\times10^{-12}\) difference in one D/Full ratio, for L2 common pose `101`, \(w=.23\). Its Full−Static denominator is only \(1.70459\times10^{-5}\).

The second reconstruction followed the published reduction order and resolved these discrepancies.

The policy gains themselves remain sound. The calibration-selected pair flag at `run_r46_c1.py:1281` needs a tolerance-aware deterministic tie convention for future use.

### 8.5 Interval membership and deterministic crossing

| Scope | Hits | Total |
|---|---:|---:|
| `subset_beta` | 132 | 135 |
| `fixed_beta1` | 135 | 135 |
| **Combined** | **267** | **270** |

All three misses are independently confirmed:

- L3 common pose, `101`, \(w=.20\).
- L3 hybrid, `101`, \(w=.25\).
- M1 common pose, `101`, \(w=.23\).

All 180 `110` and `011` rows agree on interval membership.

| Crossing status | Reconstructed count |
|---|---:|
| `INTERIOR` | 165 |
| `ENDPOINT_TIE_1.0` | 102 |
| `NO_CROSSING` | 2 |
| `DEGENERATE_MULTI` | 1 |

I additionally checked both affine-action branches for hidden alternative roots.

The unique multi-root case is **L3 subset-calibrated common pose, `101`, \(w=.25\)**. Its two legitimate roots are approximately 0.9355487470 and 0.9503948633. The CSV correctly retains the larger representative and explicitly identifies the degeneracy.

The R45 endpoint defect is repaired.

The 267/270 figure remains a descriptive, correlated CALIB grid agreement statistic. It supplies no basis for treating 270 rows as independent external predictions.

---

## 9. Primary two-axis and D-retention findings

### 9.1 Switching geometry

At the fixed L2 subset-temperature configuration and pair `110`:

| Receiver | Evaluation lower root | Evaluation upper root |
|---|---:|---:|
| Feature averaging | 0.1258755234 | 0.2285712390 |
| Hybrid `FFCFFCC` | 0.1446831149 | 0.2498107273 |
| Common pose | 0.2021501122 | 0.2737515039 |

Both endpoint orderings and strict hybrid containment of \(w=.20\) hold on CALIB.

### 9.2 Mandatory `110` and `101` comparison

| Metric, raw nats | `110` | `101` |
|---|---:|---:|
| Full−Static | 0.008064862 | 0.008115339 |
| 95% CI | [0.003233214, 0.012980786] | **[−0.001027699, 0.017426948]** |
| Full−Six | 0.002638542 | 0.002641080 |
| 95% CI | [0.001750209, 0.003516317] | [0.001680603, 0.003589651] |
| D−Static | 0.007879971 | 0.007927959 |
| D/Full | 0.977074469 | 0.976910392 |
| Linear 95% retention margin | 0.000218352 | 0.000218387 |
| Margin 95% CI | [0.000149628, 0.000285995] | [0.000150855, 0.000288104] |
| Rep-5−Static | 0.006903042 | 0.006951479 |
| \(\rho^*\) | 0.934438032 | 0.941989765 |

**The previously omitted `101` sensitivity is now disclosed correctly.**

The positive point estimate for `101` coexists with an uncertain Full−Static contrast.

The primary `110` calculation supports a positive linear retention margin on CALIB. Two M1 common-pose rows also reproduce D/Full values exceeding one, approximately 1.004268. The ratio remains appropriately uncapped.

### 9.3 Deep-degradation claim

I verified every claimed positive lower bound in `REPORT.md:83`.

- L3 feature averaging has nine qualifying rows across all three pairs at \(w=.15,.16,.20\).
- M1 feature averaging has six qualifying rows across all pairs at \(w=.15,.16\).
- The subset-calibrated hybrid has zero strictly positive Full−Static lower bounds at L3 and M1.

The revised description is accurate.

---

## 10. Complete Gate A/B/C reconstruction

### 10.1 Gate A

**PASS — all 12 configuration blocks and 336 fields reconstructed.**

After reproducing the declared aggregation convention, the maximum discrepancy across the JSON fields is \(7.12\times10^{-13}\), occurring in an uncapped shuffle-removal ratio. Ordinary utility differences remain below \(5\times10^{-16}\).

| Level | Configuration | Normalized Full−Six | Positive seeds | Gate A |
|---|---|---:|---:|---|
| L2 | FA .23 | 0 | 0/5 | FAIL |
| L2 | FA .20 | 0.002374739 | 5/5 | PASS |
| L2 | Hybrid .20 | 0.003281209 | 5/5 | PASS |
| L2 | Hybrid .23 | 0.001708361 | 5/5 | FAIL |
| L3 | FA .23 | 0 | 0/5 | FAIL |
| L3 | FA .20 | 0.001228476 | 5/5 | FAIL |
| L3 | Hybrid .20 | 0.002917219 | 5/5 | FAIL |
| L3 | Hybrid .23 | 0.000466130 | 5/5 | FAIL |
| M1 | FA .23 | 0 | 0/5 | FAIL |
| M1 | FA .20 | 0.000144938 | 5/5 | FAIL |
| M1 | Hybrid .20 | 0.002009867 | 5/5 | FAIL |
| M1 | Hybrid .23 | 0 | 0/5 | FAIL |

The normalized FA and hybrid Gate A denominators have one invalid draw at L3 and 254 at M1.

For the original L2 FA configuration, both calibration regime action differences are negative. Full, Six and static all select the same action.

Consequently:

\[
F-S=F-Q=F-\mathrm{BestStatic}=0.
\]

**Original R28 Gate A fails on CALIB.** The proposed \(w=.20\) hybrid diagnostic cannot substitute for this result.

### 10.2 Gate B and all three decomposition rows

**PASS — 135/135 CSV fields, 141/141 Gate B JSON fields and 135/135 duplicated summary fields.**

Maximum discrepancy is \(5.56\times10^{-16}\).

| Component | L2 | L3 | M1 |
|---|---:|---:|---:|
| \(K_{I,0}\) | 0.865507 | 0.894887 | 0.908924 |
| \(K_{W,0}\) | 0.801014 | 0.839282 | 0.876960 |
| \(K_{C,0}\) | 0.677018 | 0.714543 | 0.786208 |
| \(K_{C,1}\) | 0.572811 | 0.624661 | 0.733407 |
| \(T\) | 0.292696 | 0.270226 | 0.175517 |
| \(R\) | 0.064492 | 0.055605 | 0.031964 |
| \(A\) | 0.123997 | 0.124739 | 0.090752 |
| \(B\) | 0.104207 | 0.089883 | 0.052801 |
| \(R'\) | 0.080719 | 0.066513 | 0.036233 |
| \(A'\) | 0.202097 | 0.196382 | 0.135225 |
| \(B'\) | 0.009879 | 0.007331 | 0.004059 |
| \(J\) | −0.094327 | −0.082551 | −0.048743 |
| Maximum invalid denominator draws | 0 | 1 | 283 |

All three telescoping identities reconcile within tolerance.

#### L2 binding criteria

| Criterion | Point | Independent 95% CI | Result |
|---|---:|---|---|
| \(T\) | 0.292696 | [0.166180, 0.411003] | PASS |
| \(R\) | 0.064492 | **[−0.010814, 0.159756]** | **FAIL** |
| \(A\) | 0.123997 | [0.061707, 0.211207] | PASS |
| \(B\) | 0.104207 | **[−0.035252, 0.186585]** | **FAIL** |
| \(J\) | −0.094327 | [−0.151904, −0.000477] | PASS |
| Absolute FA−CP suppression | 0.248755 | [0.133300, 0.374359] | PASS |
| \(T_{60}-T_{0D}\) | 0.292696 | [0.166180, 0.411003] | PASS |
| \(T_{60}-T_{0I}\) | 0.304858 | [0.182505, 0.430139] | PASS |

**Binding classification — `SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED`.**

The reversed intervals also reproduce:

- \(B'=[-0.036656,0.036480]\).
- \(R'=[-0.000346,0.164731]\).
- \(A'=[0.130401,0.278021]\).

The report now honestly discloses the uncertainty around \(R\) and \(B\).

#### Additional hostile contrast

The report calls \(A\) the largest ordered contributor. This is true for the observed point estimates.

I independently calculated the missing paired comparisons:

| Contrast | 95% CI |
|---|---|
| \(A-R\) | [−0.025187, 0.148878] |
| \(A-B\) | [−0.101813, 0.224686] |

Neither establishes that alignment is statistically larger than the other contribution.

The negative interaction is supported under the stipulated percentile calculation, with a particularly narrow upper-end margin of approximately 0.000477.

The registered \(J\) measures order-dependent interaction across the complete path. Calling it exclusively an alignment–recalibration interaction overstates its identification.

### 10.3 Gate C — codec-level policy results

**All 31 independently reconstructible numerical and decision fields pass.**

| Metric | Original FA .23 | Hybrid .20 |
|---|---:|---:|
| INT8 utility, FP32 normalization | 0.778694487 | 0.777665733 |
| FP32 reference utility | 0.780282228 | 0.779243467 |
| INT8−FP32 | −0.001587741 | −0.001577735 |
| 95% CI | [−0.002157, −0.001178] | [−0.002162, −0.001160] |
| INT8 Full−Six | 0 | 0.003275877 |
| 95% CI | [0, 0] | [0.002780, 0.003701] |
| Fidelity | PASS | PASS |
| Retained Full−Six | **FAIL** | PASS |

I also explicitly compared FP32 and INT8 policy decisions.

The original FA .23 Full decisions agree across every history. The hybrid .20 Full decisions also agree, although 21 Six-Stat states change under separate INT8 recalibration.

The original matched Full-policy fidelity estimate therefore survives a common-decision recalculation on these data.

**Original R28 Gate C codec conjunction fails on CALIB** because the INT8 Full−Six lower bound is zero.

### 10.4 Independent 576,000-slot interleaver reconstruction

**PASS for numerical trace evaluation.**

The private trace archive digest matches its summary entry.

I regenerated the full channel-mask tensor independently using PCG64 seed 280401. Every channel mask matched exactly.

| Check | Result |
|---|---:|
| Trace dimensions | \(5\times3\times100\times16\times24\) |
| Total paired slots | 576,000 |
| Mask mismatches | 0 |
| Frame utility to aggregate NPZ error | \(3.553\times10^{-15}\) |
| Uncoded per-object reconstruction error | \(4.441\times10^{-16}\) |
| Interleaved per-object reconstruction error | \(8.882\times10^{-16}\) |

The reconstruction used the causal receive mask

\[
M'_t=(M_t\ \&\ 6)\;|\;(M_{t+1}\ \&\ 1)
\]

for 23 completed frames per 24 slots, with division by 24.

| Quantity | Independent result |
|---|---:|
| Uncoded INT8 | 0.7535242350 |
| Interleaved INT8 | 0.8387125181 |
| \(\lambda_{\rm lat}^*\) | **0.0851882831** |
| Paired 95% CI | **[0.0822895614, 0.0882730922]** |

**Engineering verdict — `INTERLEAVING_SUPPORTED`.**

### 10.5 Material limitation in byte-level evidence

`REPORT.md:71–74` requires correction.

The implementation serializes actual 784-byte packets and checks payload round trips across all five seeds. It creates 6,144 bytes of quantization metadata per seed.

However, `run_r46_c1.py:556–589,905–908` performs complete erased-byte schedule verification on only:

- Seed 2401.
- Three realizations.
- Ten objects.
- Two selected episodes per realization and object.

That is **60 bursts**, covering 1,440 paired wire slots out of 576,000, or **0.25%**.

The complete numerical test uses precomputed mask-indexed utility lookups.

The surviving archives do not retain the actual packet streams, quantized payload tensors or full metadata arrays. I can verify

\[
72\times784\times8=451584
\]

wire bits per burst and the schedule arithmetic. Independent replay of the reported byte-level payload and erased-decoder errors is impossible from the supplied exports.

The accurate description is:

> All five seeds passed in-process packet round-trip checks. Sixty bursts on seed 2401 received explicit byte-level interleaver verification. All 576,000 paired slots were numerically evaluated and independently reconstructed.

The R28 audit previously identified this exact evidence limitation. It must be resolved for confirmation.

---

## 11. Complete object-disjoint 50/50 sensitivity

**PASS — all 80 rows and 1,040 fields reproduced.**

Maximum discrepancy is \(5.46\times10^{-13}\), occurring in D/Full.

I independently refitted an additional **120** temperatures using the raw scores restricted to the four registered calibration halves.

| Check | Result |
|---|---:|
| Additional independent fits | 120 |
| Maximum stationarity residual | \(1.774\times10^{-15}\) |
| Calibration-half utility comparisons | 14,000 |
| Maximum utility difference | \(2.220\times10^{-15}\) |
| Held-out utility concavity consistency checks | 7,000 |
| Violations | 0 |

Each half uses disjoint calibration and validation object indices, retaining a fixed 100-way gallery. The sensitivity bootstrap uses PCG64 seed **20261279**, as implemented at `run_r46_c1.py:1446`.

The raw evaluation logits were not archived. Consequently, the validation-half utilities were reconstructed from the NPZs and checked for consistency across fitted temperatures. Direct raw-evaluation rescoring remains unavailable.

### 11.1 Primary pair `110`, \(w=.20\)

| Partition | Route | Full−Static [95% CI] | Full−Six [95% CI] | D/Full |
|---|---|---|---|---:|
| First→last | FFFFFFC | .010812 [.003630,.018146] | .003030 [.002055,.004027] | 97.25% |
| Last→first | FFCFCCC | .009505 [.002532,.016577] | .003240 [.001365,.005141] | 99.08% |
| Even→odd | FFFFFFF | .004908 [.002691,.007277] | .002241 [.001383,.003153] | 94.02% |
| Odd→even | FFCFCCC | .013709 [.006706,.020669] | .003157 [.001700,.004572] | 96.67% |
| First→last | Frozen FFCFFCC | .011412 [.006345,.016664] | .003170 [.002042,.004368] | 97.08% |
| Last→first | Frozen FFCFFCC | .010560 [.003627,.017602] | .003645 [.001500,.005803] | 99.44% |
| Even→odd | Frozen FFCFFCC | .010250 [.004347,.015891] | .003202 [.001852,.004514] | 98.31% |
| Odd→even | Frozen FFCFFCC | .011256 [.005458,.016937] | .002753 [.001494,.003941] | 96.84% |

All eight Full−Static and Full−Six lower bounds are strictly positive.

One refitted-route partition retains only 94.02% of Full. This precludes a universal 95% retention claim across the sensitivity analyses.

### 11.2 Additional `101` vulnerability

The report correctly discloses the refitted last→first `101` Full−Static interval.

The frozen-route version is also important:

| Last→first `101`, \(w=.20\) | Full−Static 95% CI | Full−Six 95% CI |
|---|---|---|
| Refit route | [−.007870,.010048] | [.001080,.004036] |
| Frozen FFCFFCC | **[−.003641,.024280]** | **[−.000374,.007338]** |

The second row loses both positive lower bounds. It should be disclosed alongside the existing sensitivity example.

### 11.3 Interpretation qualification

The refitted-route analysis genuinely fits its route and temperatures on 50 calibration objects.

The frozen `FFCFFCC` route originated from the full 100-object CALIB bank. Its sensitivity analysis refits the temperatures and policies on 50 objects while retaining that globally selected route.

These are overlapping internal sensitivity analyses. They do not establish four independent prospective replications or an untouched external confirmation.

---

## 12. R46-C1 report amendments

The following amendments should be issued separately while preserving the audited files and ledger.

| Priority | `REPORT.md` lines | Required correction |
|---|---|---|
| P1 | 6–11 | Qualify selective open logging and sampled monitoring. Give the official monitoring start of 88.99 s. |
| P1 | 20–23 | Reconcile cumulative accounting against the itemized queue and distinguish exact from rounded totals. |
| P1 | 29, 35, 121 | Correct the CSV to 870 rows and the all-interior maximum gradient to \(7.074\times10^{-14}\). |
| P1 | 38 | Limit fresh-disk replay claims to the implemented numerical comparisons. |
| P1 | 63 | Describe alignment as the largest observed point contribution. Disclose unresolved pairwise ranking. |
| P1 | 71–74 | Distinguish all-seed payload checks, 60 explicitly verified bursts and 576,000 numerical slots. |
| P1 | 81–82 | Describe grid agreement as correlated CALIB evidence. Retain both roots of the multi-root example. |
| P2 | 89, 93–97 | Regenerate displayed percentages and crossing values using consistent rounding. |
| P1 | 99–114 | Distinguish fully refitted and globally frozen routes. Include the adverse frozen `101` sensitivity. |

Examples of transcription corrections include:

- Line 89 D/Full — **96.63%**.
- Line 93 D/Full — **97.71%**.
- Line 94 \(\rho^*\) — **0.9420**.
- Line 95 \(\rho^*\) — **0.9708**.
- Line 96 \(\rho^*\) — **0.9422**.
- Line 97 D/Full — **95.80%**, \(\rho^*=0.9576\).

The underlying CSVs are accurate.

### 12.1 Fresh-disk replay qualification

The implementation at `run_r46_c1.py:1495–1543` reloads utility arrays and compares selected floating-point fields in recomputed tables.

It does not independently re-read and validate every final serialized CSV and JSON field. It also excludes several discrete decisions, raw beta refits, accuracy reconstruction, packet streams and metadata. The `zip` comparisons do not enforce equal record counts.

The existing helper at lines 1088–1092 contains an unreachable missing-second-operand test. The current paired comparisons share denominators, so this did not change the reconstructed results.

These limitations matter substantially more for the proposed irreversible confirmation.

### 12.2 Preprocessing claims

The corrected report accurately identifies the production pipeline as cached canonical HF-FP32 clean-gallery features plus Torch bicubic FP32 degraded queries.

The four reported degraded dual-reference minima reconcile with the summary. The lowest value is 0.9958644509, above the 0.995 acceptance threshold.

The source contains explicit abort checks against both references.

I did not rerun GPU preprocessing. The surviving evidence supports the recorded parity measurements and the stated hybrid pipeline. The scope remains 64 stratified diagnostic images per comparison.

---

# Part II — R46-V0 auxiliary CPU audit

## 13. Artifact and checkpoint integrity

**PASS — 6/6 ledger files.**

Ledger SHA-256:

```text
3ebaffff42619d31a8bab941104e8d8dc555368534330940d2b76753f4b0286f
```

Independently verified checkpoint SHA-256:

```text
7c3ec27ae28a3f87055e83211ea8cc8558bd1985d7b51742d074fb4c2fcf186c
```

I loaded the checkpoint weights on CPU and independently extracted:

- `quantize.embedding.weight` with shape \((4096,32)\).
- `quantize.ema_vocab_hit_SV` with shape \((10,4096)\).

No image or GPU work was required.

---

## 14. All ten marginal entropies

**PASS — 10/10 rows and all associated derived fields.**

Maximum entropy discrepancy is \(3.553\times10^{-15}\) bits/token.

| Scale | Tokens | Entropy | Redundancy per token |
|---:|---:|---:|---:|
| 1 | 1 | 7.986202 | 4.013798 |
| 2 | 4 | 9.739286 | 2.260714 |
| 3 | 9 | 10.953449 | 1.046551 |
| 4 | 16 | 11.644652 | 0.355348 |
| 5 | 25 | 11.589308 | 0.410692 |
| **6** | **36** | **11.803631** | **0.196369** |
| 7 | 64 | 11.935913 | 0.064087 |
| 8 | 100 | 11.913560 | 0.086440 |
| 9 | 169 | 11.860657 | 0.139343 |
| 10 | 256 | 11.612440 | 0.387560 |

For scale 6:

\[
36H_6=424.930727\text{ bits},
\]

\[
432-36H_6=7.069273\text{ bits}.
\]

The marginal redundancy is approximately 1.6364%.

### 14.1 FEC interpretation error

`REPORT.md:13,26` and `max_fec_code_rate_R` use misleading terminology.

Under an ideal marginal source-coding model and a fixed 432-use binary budget, \(H_6/12\approx0.983636\) represents the approximate **minimum required channel-code rate** for carrying that average compressed information volume.

The corresponding maximum nominal parity fraction is approximately 1.6364%.

Neither quantity guarantees finite-block lossless compression of every 36-token sequence.

Any future matched-budget FEC comparison must disclose actual payload length, coding overhead, failure handling and any shared conditioning information.

---

## 15. Exact geometry and BSC distortion

### 15.1 Independent method

I explicitly calculated the complete \(4096^2\) pairwise squared-distance matrix.

For BSC distortion I accumulated squared distances by Hamming-distance shell:

\[
D_p=\sum_i\pi_i
\sum_j p^{d_H(i,j)}
(1-p)^{12-d_H(i,j)}
\lVert e_i-e_j\rVert^2.
\]

This provides an independent direct-summation check of the published Walsh–Hadamard computation.

I also independently reconstructed the PCA-tree, recursive spectral partition and both 2-opt assignments.

**All 35 geometry rows match to within \(2.89\times10^{-15}\).**

### 15.2 Analytical random and native results

| Quantity | Independent result |
|---|---:|
| Analytical random \(d_1^2\) | 1.251042474548 |
| Empirical random mean | 1.251114212099 |
| Empirical random standard deviation | 0.001594419983 |
| Native uniform \(d_1^2\) | 1.248708647500 |
| Native/random | 0.998134494155 |
| Native cosine | 0.001570012178 |
| Native scale-6-weighted \(d_1^2\) | 1.154215827929 |
| Native empirical z-score | **−1.508740** |

The report's `−1.49` should read approximately **−1.51**.

The experiment uses 50 successive random permutations from one seeded generator. “50 random permutations” is the precise designation.

### 15.3 Complete native BSC reconstruction

| \(p\) | Uniform distortion | Scale-6-weighted distortion |
|---:|---:|---:|
| .005 | .072898998 | .067382220 |
| .010 | .141883408 | .131145485 |
| .020 | .268868266 | .248517856 |
| .050 | .574176163 | .530706780 |
| .100 | .896693611 | .828790539 |
| .150 | 1.072210438 | .991003355 |
| .200 | 1.164425359 | 1.076221862 |

### 15.4 Alternative assignments

| Assignment | Uniform \(d_1^2\) | Cosine | Weighted \(d_1^2\) | Uniform BSC(.05) | Weighted BSC(.05) |
|---|---:|---:|---:|---:|---:|
| Native | 1.248709 | .001570 | 1.154216 | .574176 | .530707 |
| PCA tree | 1.074803 | .142840 | .978964 | .506019 | .461755 |
| RSGP | 1.076921 | .144492 | .990383 | .507270 | .466914 |
| PCA + 2-opt | **1.019756** | **.185848** | **.944265** | **.486870** | **.450526** |
| RSGP + 2-opt | 1.022265 | .185193 | .945430 | .488090 | .451143 |

The native binary indexing is approximately random under the specified one-bit uniform distortion statistic. The reported reassignment improvements are genuine at the codebook level.

The PCA-2opt reduction is approximately 18.34% for one-bit distortion and 15.21% for uniform BSC(.05).

The zero-extra-channel-bit claim requires a pre-agreed, identical lookup table at both endpoints. The final permutations should be explicitly exported and hashed for any future communication experiment.

---

## 16. AWGN Hard, MAP and MMSE audit

### 16.1 Complete independent numerical reproduction

I extended the requested sanity check to every AWGN row.

Using the reconstructed assignments, normalized scale-6 prior and exhaustive 4,096-candidate posterior probabilities, I independently reproduced **all 21 AWGN rows**, including BER, symbol-error rates and all four MSE metrics.

Maximum numerical discrepancy is \(2.22\times10^{-16}\).

| SNR | Hard native | MAP native | MMSE native, empirical | MMSE PCA-2opt, empirical | Native MMSE reduction |
|---:|---:|---:|---:|---:|---:|
| −4 | 1.057843 | .836366 | .514558 | .488333 | 51.36% |
| −2 | .938667 | .792765 | .485264 | .446874 | 48.30% |
| 0 | .723583 | .635013 | .408848 | .361097 | 43.50% |
| +2 | .430888 | .389208 | .267145 | .224368 | 38.00% |
| +4 | .162866 | .150276 | .111059 | .089657 | 31.81% |
| +6 | .031181 | .028606 | .022277 | .019489 | 28.55% |
| +8 | .002826 | .002475 | .002068 | .001322 | 26.83% |

The likelihood and posterior-mean estimator are mathematically correct. The posterior sum is exact conditional on each sampled observation. The reported average MSE remains a Monte Carlo estimate.

### 16.2 Confirmed cross-assignment pairing discrepancy

**Material amendment required.**

`REPORT.md:50` states that 4,096-token draws have identical BPSK symbols with paired Gaussian noise.

The implementation at `run_r46_v0.py:294–303,467–471` resets the RNG and samples from each assignment's separately permuted prior.

This preserves the correct marginal source distribution for every assignment and reproduces the same Gaussian noise array. It does not preserve original token identity across assignments.

I independently compared the resulting samples.

| Comparison against native | Identical original token IDs | Identical transmitted 12-bit words |
|---|---:|---:|
| PCA-2opt | **0/4096** | 166/4096 |
| RSGP-2opt | **2/4096** | 21/4096 |

Within each assignment, Hard, MAP and MMSE are correctly paired.

Cross-assignment claims need an explicit correction.

### 16.3 Independent common-source-token sensitivity

I additionally repeated the four plotted SNR comparisons using identical original token IDs and identical Gaussian noise samples across mappings, encoding each source through its assignment-specific inverse permutation.

| SNR | Published PCA MMSE | Common-source PCA MMSE | Extra reduction over native MMSE |
|---:|---:|---:|---:|
| −2 | .446874 | .446475 | 7.99% |
| 0 | .361097 | .361183 | 11.66% |
| +2 | .224368 | .226201 | 15.33% |
| +4 | .089657 | .091673 | 17.46% |

The analogous RSGP improvements are 6.96%, 10.13%, 13.46% and 15.56%.

The directional finding survives the corrected pairing.

### 16.4 Scientific claim calibration

`REPORT.md:60` requires three changes.

1. Across the four displayed SNRs, the native MMSE improvement ranges from **31.81% to 48.30%**, including the omitted lower value at +4 dB.
2. The common-source experiment supports complementary benefits from reassignment and posterior-mean estimation.
3. “Genuinely additive” is unsupported in the mathematical sense.

For the common-source PCA experiment, the hard-decision assignment advantage exceeds the MMSE assignment advantage by approximately 0.05863, 0.05520, 0.03200 and 0.01324 squared-distance units respectively.

These are measurable interactions. A defensible conclusion is that reassignment retains incremental value after Bayesian MMSE reception.

The codebook results establish neither downstream image quality nor semantic readability improvements.

---

# Part III — R47 pre-unseal release audit

## 17. Governing historical requirements

I independently verified the document digests of the governing R28 registration and S2 amendment.

| Governing document | SHA-256 |
|---|---|
| `R28_adversarial_review.md` | `a94d92744abc02d55cb37e27ee564b8dc69c95b5266ad9ec9cc85e54eb85c949` |
| `R28_S2_amendment_codex.md` | `0430bcf1b14b3229617ae27fc5458920e25451e21d17977334aab347150f0600` |

The S2 amendment explicitly preserves every other R28 gate and resource condition.

The subsequent R28 independent audit requires new prospective authorization, correction of its P0 defects and a demonstrated bounded workload before confirmation release.

These requirements directly affect the R47 claim of complete preservation.

---

## 18. R45-AUDIT §21.1 — Original R28 track

### 18.1 Requirements correctly restored

| Required item | R47 lines | Finding |
|---|---:|---|
| Frozen L2 without reselection | 18, 25–28 | PASS |
| Exact CALIB estimate | 27 | PASS |
| Inclusive confirmation eligibility | 27 | PASS |
| Absolute shift ≤ .10 | 27 | PASS |
| Fractional classification ties | 25 | PASS in prose |
| Feature averaging | 35 | PASS |
| `subset_beta` | 35 | PASS |
| Pair `110` | 35 | PASS |
| \(w=.23,\ H=16\) | 35 | PASS |
| Original normalized utility | 21, 35 | PASS |
| Five registered seeds | 17, 39 | PASS |
| Paired 20,000-draw bootstrap | 20 | PASS in principle |
| Gate A substantive criteria | 36–42 | PASS |
| Gate B substantive criteria | 44–55 | PASS |
| INT8 fidelity thresholds | 56–57 | PASS |
| Independent engineering interleaver verdict | 58 | PASS |
| Failure cannot be rescued by Track 2 | 5, 43 | PASS |

The registration should additionally print the original \(6007/36000\) reference explicitly alongside its derived band.

The shift criterion is presently redundant within the specified band, but retaining it preserves the original rule.

### 18.2 Requirements still missing or altered

**Track 1 is not preserved verbatim.**

The statement at lines 32–34 is materially inaccurate.

| Original R28 requirement | R47 deficiency |
|---|---|
| Complete six-receiver, two-rule, three-spacing factorial | Only four base receivers are explicitly specified. Alternative pooling definitions and control coverage are omitted. |
| Exact \(H=4,8,16\) history enumeration | Only \(H=16\) is specified. |
| Explicit calibrated score and optical operator definitions | Several constants, preprocessing operations and random-key rules remain implicit. |
| Frozen-policy bootstrap with nonlinear recomputation | Draw specifications exist, but policy and denominator recomputation rules remain incomplete. |
| Reversed component estimates and intervals | Telescoping identities appear without an explicit requirement to export every reversed interval. |
| Exact zero-gain cases | Missing-value and ratio handling remains incomplete. |
| Matched INT8 fidelity policy | Common decisions versus separately recalibrated decisions remain unspecified. |
| Full reconstructible packet evidence | Packet dimensions are specified, but the required surviving byte streams and metadata are absent from the export contract. |
| Complete raw calibration and evaluation evidence | Only L2 60° calibration scores are explicitly promised. |
| S5 end-to-end replay | A tolerance is stated without a complete replay and comparison contract. |
| R26 administrative restrictions | Missing explicit preservation of cooperative RS restrictions and historical-probe disclosure. |
| Exact-M1 diagnostic | Three levels retained, but separate zero-tuning M1 reporting remains unspecified. |
| Historical stage resource requirements | A new 1,200-second cap is proposed without an explicit prospective supersession of the historical cumulative stage limits. |

These are substantive protocol omissions.

### 18.3 Track 1 verdict function is incomplete

Lines 59–62 leave at least two valid outcomes without a unique verdict.

| Gate A | Gate B | Gate C | Existing classification problem |
|---|---|---|---|
| PASS | Suppression only | Either | Neither full pass nor the stated A-failure suppression branch applies. |
| PASS | Full mechanism | FAIL | Both A and B survive, but the stated full-pass conjunction fails. |

The original R28 reporting rules also preserve a meaningful A-only outcome when B fails. The proposed simplified failure label loses that distinction.

This is a **P0 preregistration defect**.

---

## 19. R45-AUDIT §21.2 — Separate two-axis track

The following elements are satisfactorily fixed in lines 68–85:

- Exactly 100 physical objects.
- The 24/24/24 viewpoint split.
- Three optical realizations.
- Five seeds.
- Frozen L2.
- `subset_beta`.
- Seven-mask routing order.
- Frozen `FFCFFCC`.
- Primary `110` and mandatory `101` sensitivity.
- \(H=16\).
- Primary \(w=.20\).
- Secondary .15 and .25.
- Supplementary .16 and .23.
- Object-clustered uncertainty.

**Remaining ambiguity.** Line 85 should explicitly specify `60°` for the primary P1–P3 quantities. P4 should explicitly use the base-receiver decomposition independently of the hybrid's pair and route.

The numerical hardening required below does not require changing the scientific hypothesis.

---

## 20. R45-AUDIT §21.3 — Transfer versus re-estimation

### 20.1 Substantial improvement

The R47 proposal now separates structural transfer from fully transported nuisance parameters.

| Component | Proposed treatment | Finding |
|---|---|---|
| Optical level | Frozen | Clear |
| Calibration mode | Frozen | Clear |
| Hybrid route | Frozen | Clear |
| Pair | Frozen | Clear |
| Weight | Frozen | Clear |
| \(H\), D definition | Frozen | Clear |
| Subset temperatures | Confirmation cal views | Direction clear |
| Static and Bayes policies | Confirmation cal views | Direction clear |
| INT8 quantization | Confirmation cal features | Direction clear |
| Fully transported auxiliary analysis | CALIB parameters | Incomplete operational definition |

### 20.2 Remaining gaps

**The transfer specification is not yet completely unambiguous.**

1. **Beta granularity.** Specify independent fits for each applicable level, seed, spacing, receiver, subset size and codec condition.
2. **Policy pooling.** Specify whether the primary policy is fit from pooled five-seed calibration utilities or averaged over five seed-specific policies.
3. **Seed gate.** Specify whether the five positivity checks use separate calibration-frozen policies per seed. The inherited R28 implementation does.
4. **Feedback channel.** Freeze Rep-5 error probability, bit mapping, majority decision, posterior redecision, transmission charge and tie rules.
5. **Interleaver.** Freeze its schedule and channel generation independently of evaluation utilities.
6. **Auxiliary transport.** Identify the actual CALIB parameter files, hashes, exact precision, receiver-specific beta lookup, seed alignment, action tables and thresholds.
7. **Auxiliary transport custody.** Line 15 promises only confirmation data and DINO access. Line 81 requires CALIB-derived parameters. A prospectively hashed parameter-only bundle needs explicit treatment under the firewall.
8. **Calibration/evaluation separation.** Require a verifiable freeze of every fitted policy before evaluation labels, utilities, roots or oracle diagnostics enter the analysis.

The present prose prohibits obvious evaluation leakage. No executable evidence yet demonstrates that the prohibition will be enforced.

---

## 21. R45-AUDIT §21.4 — Four predictions

### 21.1 T2-P1 — Switching geometry

**Substantively falsifiable, with a counting error and missing denominator rules.**

Lines 89–90 say “ALL FIVE” while displaying **six** strict inequalities.

There are two comparisons in each endpoint ordering and two in the containment requirement.

The endpoint estimates are appropriately classified as descriptive forecasts.

The registration still needs to define:

\[
\Delta_z(w)=
P_z^\top[u(m)-u(m\land p)]
-wP_z^\top u(m\land\bar p)
\]

and

\[
w_z=
\frac{P_z^\top[u(m)-u(m\land p)]}
{P_z^\top u(m\land\bar p)}.
\]

Freeze the sorted roots, strict interior rule, invalid slope treatment, collapsed intervals, roots outside the operational domain and the exact numerical margin convention.

The primary ordering must use the same fixed `110` pair for all three receivers.

### 21.2 T2-P2 — Positive policy gains

**The scientific thresholds are satisfactorily falsifiable.**

The proposal fixes:

- Full−Static ≥ .0020 nat and positive lower bound.
- Full−Six ≥ .0010 nat and positive lower bound.
- Positive Full−Six in all five seeds.

These thresholds resolve the original ambiguity.

The outstanding issues are the frozen-policy aggregation and bootstrap conventions identified in Section 20.

### 21.3 T2-P3 — D retention

**The linear noninferiority formulation is sound.**

The proposal correctly requires both an uncapped point ratio and a positive lower bound on:

\[
M_{95}=(U_D-U_{\rm Static})
-.95(U_{\rm Full}-U_{\rm Static}).
\]

The remaining inconsistency concerns effectively zero positive denominators.

R46 leaves its ratio blank when the denominator is at most \(10^{-12}\). R47 currently mentions only nonpositive denominators here, alongside a separate generic tie rule.

The binding rule should explicitly require:

\[
\Delta_{\rm Full-Static}>10^{-12}.
\]

Otherwise record `D_over_Full=null`, retain the gains and linear margin, and classify P3 as failed.

The point-ratio requirement should use the point denominator only. Bootstrap inference must operate on paired linear margins without filtering draws based on bootstrap gain signs.

### 21.4 T2-P4 — Suppression and interaction

**The proposed directional and effect-size criteria are objectively falsifiable.**

The additional \(A\ge.05\) requirement and positive lower bound are particularly useful.

The explicit non-substitution clause at line 114 correctly prevents P4 from replacing the full R28 mechanism test.

The specification must still bind:

- Exact signed \(\kappa_3\) definitions.
- All six ordered and reversed components.
- Both zero-degree controls.
- Per-receiver and per-draw normalization.
- Denominator scope and threshold.
- The distinction between negative path interaction and a uniquely identified alignment-specific causal mechanism.

The CALIB \(J\) upper endpoint is only approximately 0.000477 below zero. Numerical conventions cannot remain discretionary.

---

## 22. R45-AUDIT §21.5 — Final decision function

### 22.1 Track 2 logical structure

The three Track 2 cases at lines 124–126 are exhaustive for finite Boolean P1–P4 outcomes.

| Condition | Proposed verdict |
|---|---|
| P1, P2, P3 and P4 pass | `TRACK2_TWOAXIS_CONFIRMED` |
| P1 and P2 pass, P3 or P4 fails | `TRACK2_PARTIAL_POLICY_ONLY` |
| P1 or P2 fails | `TRACK2_REFUTED` |

The independent-track anti-rescue provision is appropriately explicit.

The term `REFUTED` should be defined as failure of the registered confirmation criterion. A confidence interval crossing zero may reflect imprecision without establishing a directional contradiction.

### 22.2 Defects remaining

| Defect | Consequence |
|---|---|
| No explicit precedence between invalid execution and optical failure | A broken run could receive an inconclusive scientific label. |
| “Any non-finite value” conflicts with legitimately undefined diagnostic ratios | A genuine zero-gain control could invalidate an otherwise valid run. |
| P4 denominator violation is simultaneously a gate failure and global invalidation | Different implementations can reach different final verdicts. |
| Ineligible L3/M1 denominator behavior is unspecified | The exact Attempt 0 failure can recur. |
| Missing fit versus valid constrained optimum is undefined | Bound solutions may be accepted or rejected inconsistently. |
| Strict comparison tolerance is not fully formalized | Equality handling differs between policy selection, scientific gates and root ordering. |
| “Stop” after optical failure conflicts with exporting all levels | Operational behavior is ambiguous. |
| Holm correction is offered without a specified family and testing procedure | Secondary promotion remains discretionary. |
| `INT8` appears in the descriptive list at line 128 | This conflicts with its binding status in Track 1 Gate C unless scoped to Track 2. |
| Retry requires new approval without a post-exposure outcome rule | An aborted attempt could create an undeclared decision opportunity. |

These gaps prevent release under a one-shot standard.

---

## 23. R45-AUDIT §22 — Complete remediation checklist

I verified both historical R45 ledgers independently. R45-C1 passes 12/12 historical hashes and R45-V1 passes 4/4.

| R45 mandatory action | R46-AUDIT disposition |
|---|---|
| Preserve R45 artifacts and issue attributed invalidation | **CLOSED** |
| Replace literal 1.0 with fitted singleton beta | **CLOSED** |
| Verify singleton utilities and all accuracies | **CLOSED** |
| Export objectives, gradients and scoring evidence | **CLOSED for requested L2 CALIB refit**, incomplete for full confirmation replay |
| Regenerate affected fixed-temperature rows and decompositions | **CLOSED** |
| Publish strong-receiver `101` | **CLOSED** |
| Disclose abandoned 50/50 split | **CLOSED**, with new sensitivity reconstruction |
| Resolve prospective resource-cap discrepancy | **CLOSED for R46**, cumulative queue update outstanding |
| Register complete confirmation mathematics and procedure | **OPEN — P0** |
| Independently verify final execution, storage, firewall, monitoring and replay implementation | **OPEN — P0** |
| Deterministic rho endpoint handling | **CLOSED for reconstructed grid** |
| Narrow preprocessing and continuous-monitoring claims | **SUBSTANTIALLY CLOSED**, precision amendments remain |
| Correct V1 10/14 count | **CLOSED by attributed amendment, literature note and corrected figure** |
| Record sorted-ID bootstrap, prompts, BF16 ties and uncertainty limitations | **CLOSED by V1 amendment** |
| Correct STAC and SAVAR comparisons | **CLOSED against R45's specified corrections** |

### 23.1 Independent V1 count confirmation

I independently recomputed the binary failure subset from `r45_v1_per_image.csv`.

Among the fourteen Clean→S6+AR binary failures, ten retain correct four-way MCQ answers.

The four MCQ failures are:

```text
533206
180487
210032
179642
```

The corrected PNG figure visibly states `10/14`. The updated literature note and amendment agree.

The preserved original V1 report still says `11/14` at line 36. Its superseding amendment must remain the authoritative citation.

The literature-note review establishes that the previously required corrections were incorporated. It does not constitute a new external literature search.

---

# Part IV — Binding pre-unseal blockers

## 24. P0 custody incompatibility in the proposed confirmation implementation

The most immediate engineering defect is at **R47 registration line 15**.

The named historical `open_audit.so` was designed to prohibit confirmation access.

Its source at `experiments/R32-C1_dinov2_aloi_preproc_qual/open_audit.c:38–50` explicitly marks matching confirmation paths as forbidden. Its interception functions return access-denied errors for those paths.

Using that same compiled interposer for the proposed authorized confirmation would reject required reads.

Moreover, the R46 supervisor's acceptance logic at `supervisor_r46_c1.py:336–357` rejects logged confirmation accesses. Reusing that logic unchanged would also invalidate a legitimate confirmation attempt.

A confirmation-specific, independently reviewed custody implementation is required.

The inspected workspace contains no R47 experiment directory, qualified R47 runner, R47 supervisor, R47 replay implementation or R47 queue authorization.

**A proposed filename does not establish execution readiness.**

---

## 25. Exact minimum line-level amendments before unsealing

All line references below refer to the audited version of `PREREGISTRATION_R47_ALOI_CONFIRM.md`, SHA-256 `96bf0aa1…2031880`.

### Patch 1 — Lines 3–5 and 32–35

Replace the claim of complete verbatim preservation with an explicit hierarchy of governing documents.

Bind the R28 registration, S2 amendment and R28 independent-audit corrections by their exact hashes.

List every prospective engineering amendment separately. Preserve the original scientific gates, R26 administrative restrictions and exact-M1 diagnostic.

Require a new registration digest and independent approval of that precise version.

### Patch 2 — Lines 14–15

Specify a confirmation-specific, deny-by-default isolation and audit implementation.

Require:

- Independently approved confirmation-only access.
- Complete exclusion of CALIB images, archive contents, reserved data, unrelated holdouts and unapproved caches.
- Separate authorization for a hashed, parameter-only CALIB transport bundle.
- Exact manifest-rank, class-index, canonical-path, dimensions, byte-count and digest checks inside the authorized run.
- Exactly 7,200 unique authorized PNG reads.
- Zero unexpected or prohibited access attempts.
- Actual mount receipts and independently retained access logs.

Test the entire access-control mechanism with synthetic fixtures before any confirmation access.

### Patch 3 — Lines 16–19

Freeze the complete optical and inference pipeline.

Include:

- 24-pixel top and bottom black padding.
- Canonical 192×192 to 128×128 resize and interpolation.
- L2, L3 and M1 parameter tuples.
- Optical random generator, split-specific keys, noise, cutout, blur and realization ordering.
- Exact 64-image parity indices and all reference seeds.
- Model, processor, configuration and runtime digests.
- FP32 and TF32 settings.
- Explicit 0_D idempotence and wrong-pose misalignment assertions.

The existing 0.995 abort threshold must remain unchanged.

### Patch 4 — Lines 20–22

Specify the complete six-receiver factorial for every registered spacing and calibration mode.

Bind the outer gamma convention for log-opinion and late-probability pooling.

For every fit, record applicable observations, subset masks, objective, bounds, root tolerance, fitted value, gradient, bound flags, status and failure disposition.

Freeze the bootstrap matrix order, integer representation, seed and reduction sequence. Require fixed gallery, calibration fits and policies throughout bootstrap resampling.

Preserve exact fractional Acc1 calculations using rational arithmetic or an equivalent exact representation.

### Patch 5 — Lines 25–28

Add the explicit \(6007/36000\) reference and exact count computation.

Specify that optical failure sets both scientific verdicts to `OUT_OF_REGIME_INCONCLUSIVE` while retaining required diagnostics where execution remains valid.

Prohibit using the optical-failure branch to bypass audit, custody or resource failure.

### Patch 6 — Lines 35–42 and 77–80

Bind the exact E/O probability vectors, equal prior, mask ordering, two action-payoff equations and \(H=4,8,16\) enumeration.

Specify:

- Exact Six-Stat conditional likelihood aggregation.
- Exact mixture-conditional shuffle.
- D aggregation over count differences.
- Static, Full, Six and D tie-breaking.
- Pooled five-seed calibration for aggregate policy construction.
- Seed-specific calibration for the five positivity checks.
- Frozen policy application during bootstrap.
- Rep-5 channel, majority decoding, posterior redecision and feedback charge.

Explicitly forbid evaluation-derived action selection, interval optimization and oracle deployment.

Export all zero-gain cases and uncapped shuffle-removal ratios with a defined null-denominator status.

### Patch 7 — Lines 44–55 and 106–114

Print the exact signed definitions of \(K,T,R,A,B,R',A',B',J\) and both control contrasts.

Require all reversed estimates and confidence intervals regardless of outcome.

Use a positive \(u_1>10^{-12}\) guard for every required primary calibration, evaluation and bootstrap normalization.

For L3/M1, retain finite estimates and explicitly mark affected normalized intervals undefined, including counts of invalid draws.

Provide one unambiguous disposition for a missing required L2 denominator.

### Patch 8 — Lines 56–58

Lock the complete codec and latency contract.

Require:

- Identical FP32-derived Full-policy decisions for the matched INT8 fidelity test.
- Explicitly designated INT8-calibrated Full and Six policies for the retained advantage test.
- Common FP32 normalization for the fidelity contrast.
- A separately specified interleaver normalization.
- Exact packet header, byte order, codec ID, sequence numbers, CRC, quantizer rounding, scales, metadata and clipping.
- Reconstructible complete byte streams and schedule boundaries.
- The 24-slot, 23-completed-frame convention, three flush packets, common channel masks and equal wire charge.
- Explicit accounting for any inherited RS padding and clear analytical-only treatment of cooperative RS.

Freeze the deterministic trace generation order, seed and all dimensions.

### Patch 9 — Lines 59–62

Replace the incomplete Track 1 decision function with a total mapping.

After valid execution and optical eligibility, retain this minimum distinction:

| Gate A | Gate B | Gate C codec | Binding outcome |
|---|---|---|---|
| PASS | Full | PASS | Full R28 external transfer |
| PASS | Full | FAIL | Policy and mechanism supported, codec failure |
| PASS | Suppression only | Either | Policy and suppression supported, mechanism unconfirmed |
| PASS | Failed | Either | Policy-only transfer |
| FAIL | Full | Either | Mechanism transfer without frozen-weight policy transfer |
| FAIL | Suppression only | Either | Suppression only |
| FAIL | Failed | Either | Phase-B transfer failure |

Always export the three gate outcomes separately. The interleaver retains its independent engineering classification.

### Patch 10 — Lines 74–85

Specify the primary Track 2 `60°` spacing explicitly.

Freeze the mapping `FFCFFCC` in the declared mask order, independently of confirmation-calibration route results.

Specify the exact CALIB-transported beta and policy files, parameter indexing, precision and hashes.

Require an immutable calibration-policy freeze receipt before evaluation-side policy analysis. Keep the confirmation-refitted route and transported-parameter analyses strictly auxiliary.

### Patch 11 — Lines 87–91

Correct “ALL FIVE” to **“ALL SIX.”**

Bind the root formula in Section 21.1 of this audit.

Specify that each required slope must exceed \(10^{-12}\), endpoints must be finite, and each strict comparison must exceed the declared numerical margin.

Define collapsed, missing, reversed and out-of-domain intervals prospectively. Prohibit evaluating a substitute pair.

### Patch 12 — Lines 93–104

Retain the existing P2 effect thresholds and P3 linear noninferiority test.

Explicitly require:

\[
\Delta_{\rm Full-Static}>10^{-12}.
\]

Otherwise P3 fails, its ratio is null, and the linear margin and raw contrasts remain visible.

Forbid discarding bootstrap replicates with small or negative Full gains.

### Patch 13 — Lines 118–128

Require a single ordered decision function with unconditional precedence.

1. Firewall, custody or resource breach — `INVALID_OR_KILL_STOP`.
2. Missing required evidence, failed fits, nonfinite required values, failed parity, failed invariants or failed replay — `INVALID_EXECUTION_FAILURE`.
3. Valid execution with failed optical eligibility — `OUT_OF_REGIME_INCONCLUSIVE`.
4. Valid eligible execution — independently evaluate Track 1 and Track 2.
5. Require subsequent independent audit acceptance before confirming any scientific result.

Distinguish intentional null diagnostics from unexpected nonfinite values.

Specify that the \(10^{-12}\) strict-comparison convention applies to scientific inequalities, while inclusive effect thresholds follow their registered unrounded comparisons. Freeze action-level and classification-tie rules separately.

Make secondary analyses descriptive-only unless a complete hypothesis family, test statistic and multiplicity procedure are prospectively registered. Limit the descriptive INT8 designation to Track 2.

### Patch 14 — Line 129

Obtain explicit prospective authorization for the new confirmation budget and timing regime.

The original S2 amendment preserves cumulative 60/180/435/650/720-second stage limits. A proposed 1,200-second confirmation run requires a separate formally authorized engineering amendment.

The new authorization must bind:

- Cumulative stage limits, including imports and teardown.
- Exactly one owned GPU worker.
- Independent wall-clock enforcement and shutdown margin.
- Synchronized lifetime allocated and reserved memory assertions.
- Final monitor and open-audit digests.
- Raw post-exit PID snapshots.
- Failure-path receipts and charges.
- Immutable attempt-specific output directories.
- A conservative measured end-to-end runtime and storage forecast.

Once confirmation outcomes have been exposed, a failed execution cannot automatically become another attempt under the same one-shot claim. Preserve all exposure and failure evidence and explicitly adjudicate whether any future analysis can retain confirmatory status.

### Patch 15 — Insert a dedicated S5 evidence and replay section after line 129

Require lossless exports of:

- Raw calibration and evaluation scores for every required fit and diagnostic.
- Object, viewpoint, seed, mask, spacing, receiver and temperature identifiers.
- All fitted parameters, objectives, gradients and failed cases.
- Per-object utilities and accuracy records.
- Histogram likelihoods, aggregation maps, posterior decisions and shuffle weights.
- \(g_2,g_3,\kappa_3\), ordered and reversed components and denominator diagnostics.
- Complete bootstrap indices, resampling order and reduction convention.
- Full reconstructible codec bytes, metadata and paired traces.
- Source, model, configuration, authorization and attempt receipts.

For scale, an uncompressed six-receiver, three-spacing, three-level, five-seed, seven-mask, two-split float64 score matrix at 7,200×100 scores per block occupies approximately **21.77 GB**, before codec and other exports. Shared-score deduplication is acceptable when reconstruction is lossless and explicitly verified.

Require fresh replay from finalized disk exports with:

\[
\max_{\text{all numerical metrics and CI endpoints}}
|\mathrm{replay}-\mathrm{reported}|\le10^{-12}.
\]

Require exact equality of counts, keys, categorical decisions, packet identities, trace masks and bootstrap indices.

Require an external non-self-embedding SHA-256 ledger and independent CPU reconstruction.

### Patch 16 — Executable pre-release qualification

This is the remaining mandatory R45 §22 implementation gate.

Before any unsealing, independently inspect and qualify the actual final:

- R47 runner.
- Confirmation-specific supervisor.
- Access-control implementation.
- Storage and export implementation.
- Independent disk replay.
- Decision-function implementation.
- Prospective queue authorization.

Use synthetic fixtures to exercise threshold equality, missing fits, denominator failures, failed parity, invalid monitor samples, process failure, serialization corruption, forbidden access and incomplete exports.

This qualification is **`NOT_RUN`**. The current proposal cannot satisfy it through prose alone.

---

# Part V — Final scientific judgment

## 26. What survives Round 46

The following findings survive independent reconstruction.

1. The R45 literal-temperature bug is repaired for all applicable base receivers.
2. ALOI-CALIB L2 uniquely meets the amended operating-point criterion.
3. The corrected L2 suppression contrast is positive, with \(T=0.292696\).
4. Ordered alignment is positive, and the path interaction has a negative percentile upper endpoint.
5. The ordered rigid-phase and recalibration contributions individually remain unresolved.
6. The original FA \(w=.23\) policy fails on CALIB.
7. The separately proposed hybrid \(w=.20\), `110` policy has positive paired gains and a positive linear D-retention margin on CALIB.
8. The `101` sensitivity materially weakens the Full−Static evidence.
9. The paired causal interleaver has a positive numerical latency break-even advantage under the simulated channel and registered flush cost.
10. Frozen VAR-d16 native binary-index geometry is near the random-assignment reference. Static reassignment and posterior-mean reception provide reproducible complementary embedding-space benefits.

None of these findings establishes completed external confirmation.

## 27. Final binding verdicts

### R46-C1 Verdict: `PASS_WITH_AMENDMENTS`

The central P0 temperature defect is repaired. All requested raw L2 beta fits, singleton invariants, 270 policy rows, three decompositions, 80 sensitivity rows and independently reconstructible gate outcomes survive numerical verification.

Mandatory amendments concern report transcription, evidence coverage, sampled byte verification, reduction-order sensitivity, scope of mechanistic claims and cumulative queue accounting.

### R46-V0 Verdict: `PASS_WITH_AMENDMENTS`

All ten entropy rows, 35 geometry rows and 21 AWGN rows reproduce independently. The reported cross-assignment pairing is incorrect. The common-source sensitivity preserves the directional finding. Correct the FEC-rate terminology, z-score, MMSE percentage range and additive-benefit claim.

### R47 ALOI-CONFIRM Pre-Unseal Decision: `NO-GO`

The six critical release conditions remain unresolved:

1. Complete preservation of the original R28 scientific and evidence requirements.
2. A total, precedence-ordered decision function.
3. Fully specified fitting, feedback, denominator and tie conventions.
4. A qualified confirmation-specific firewall and custody implementation.
5. Prospectively authorized resource limits with demonstrated bounded execution.
6. Independently reviewed executable storage, serialization and end-to-end replay.

**Apply the sixteen line-level patches in Section 25 and obtain a fresh independent pre-unseal audit of the resulting registration and implementation.**

**ALOI-CONFIRM must remain sealed.**