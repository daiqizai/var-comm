# R4-AUDIT — Independent Raw-Log Verification & Holdout-Seal Audit

**Audit date:** 2026-12-28 UTC  
**Scope:** R4-C1 and R4-C3 development experiments  
**Disposition:** **BLOCK CONFIRMATION FOR BOTH CANDIDATES**  
**Audit mode:** Read-only, independent numerical reconstruction and source inspection

---

## 1. Executive ruling

Both experiments reproduce their reported numerical results to floating-point precision. Their negative headline decisions are justified. However, this audit identifies a **critical implementation defect in R4-C3**, a material limitation of its forecast-blind comparator, and an important interaction between receiver confidence and verification cost in R4-C1.

| Finding | Independent ruling |
|---|---|
| R4-C1 numerical integrity | PASS |
| R4-C1 Hypothesis A | **FAIL** |
| R4-C1 Hypothesis B | **FAIL** |
| R4-C1 prospective confirmation power | **FAIL** |
| R4-C3 numerical replay integrity | PASS |
| R4-C3 SD1.5 renderer correctness | **FAIL — critical DDIM indexing defect** |
| R4-C3 finite-utility claim | **FAIL** |
| R4-C3 genuine BBH threshold advantage | **FAIL** |
| R4-C3 GPU runtime budget | PASS |
| R4-C3 fully frozen rehearsal | **FAIL** |
| Unauthorized holdout accesses observed | **0** |
| R4-C1 confirmation release | **BLOCKED** |
| R4-C3 confirmation release | **BLOCKED** |

### 1.1 Three findings requiring changes to the Round 4 interpretation

1. **R4-C1's verification hump genuinely disappears when the channel-aware receiver gains continuous local confidence at the registered R4 price.** On exactly the same R4 observations, changing the receiver from binary local information to 16 local confidence bins changes the noisy-endpoint hump from **+35.571 / +28.984 pp** to **−0.178 / −2.063 pp**. However, reducing the price to R3's 0.22 also eliminates the binary receiver's hump. The cross-round difference has multiple causes.

2. **R4-C3's fresh SD1.5 trajectory is algorithmically incorrect.** `live.py` reconstructs each latent using the current diffusion coefficients instead of the next diffusion coefficients. The update mathematically cancels the denoising transition. This explains a fundamental incompatibility between the fresh and archived DINO curves and invalidates a claim of successful live end-to-end DDIM reproduction.

3. **R4-C3's +19.300 pp exact-completion advantage is highly comparator-dependent.** An independent, causal, forecast-blind schedule evaluated on the same recorded traces achieves **62.200% / 69.760%**, versus the reported blind portfolio's **50.000% / 65.000%**. The corresponding advantage of the reported aware policy falls to **7.100 / 8.180 pp**. This is a post hoc diagnostic, but it demonstrates why the original 19.300 pp cannot be interpreted as an intrinsic value of forecast information.

---

## 2. Audit procedure and numerical tolerances

All reconstruction scripts used the specified frozen Python 3.10 executable through in-memory heredocs, with bytecode generation disabled and the requested temporary-directory environment variable.

No repository source, experiment artifact, checkpoint, result file, or authorization state was modified. No confirmation evaluator was invoked. No GPU computation was launched.

The audit used the Round 4 experimental plan, adversarial review, experiment-specific instructions, frozen protocols, source files, development data, raw records and aggregate tables.

### 2.1 Independent integrity checks

| Check | Result |
|---|---:|
| C1 locked artifacts checked | 92/92 |
| C1 permitted input hashes checked | 7/7 |
| C1 raw numerical series checked | 973/973 |
| C1 raw unit/block rows reconstructed | 770,390 |
| C1 ledger entries checked | 1,038 |
| C1 primary paired CSI contrasts reconstructed | 276 |
| C3 locked source files checked | 23/23 |
| C3 locked development inputs checked | 6/6 |
| C3 locked results checked | 28/28 |
| C3 renderer/checkpoint files checked | 31/31 |
| C3 live timing episodes checked | 3,000 |
| C3 evaluation rows checked | 202,000 |
| C3 individual policy records reconstructed | 482,000 |
| C3 action-specific completion records checked | 1,928,000 |

All checked lock hashes matched their corresponding files.

**Development-lock SHA-256 values**

| Experiment | SHA-256 |
|---|---|
| C1 | `a1252e4fe3ed87adb8bacc9761f51ab490574fb1b23e20970a695701cb774c3b` |
| C3 | `d43abae717d7de3b0f7ae17ab23403f6c9b25e484e35796f0db8d2a13372b3d7` |

### 2.2 Maximum numerical discrepancies

The distinction between full-precision reconstruction error and publication rounding is essential.

| Quantity | Maximum absolute discrepancy |
|---|---:|
| C1 raw-series checksums and catalog means | 0 |
| C1 aggregate CSV versus corresponding JSON values | 0 |
| C1 independent raw-to-aggregate reconstruction | **1.116 × 10⁻¹⁴** |
| C1 archived R3 parity, stored actual versus reference | 9.048 × 10⁻¹⁵ |
| C1 independent R3 reconstruction versus archive | 9.104 × 10⁻¹⁵ |
| C1 independent causal attack replay | 1.110 × 10⁻¹⁶ |
| C1 six-decimal R4-REV comparison | 4.856312 × 10⁻⁷ |
| C3 live quantiles, medians and ratios | 0 |
| C3 independently reconstructed terminal policy utilities | 0 |
| C3 nominal gains, deadline and degradation grids | 0 |
| C3 simultaneous contrast reconstruction | 0 |
| C3 independent toy DP and power calculations | **1.110 × 10⁻¹⁶** |

The C1 maximum comes from a different floating-point summation order in the capacity reconstruction. All primary numerical discrepancies are below the requested \(10^{-12}\) tolerance.

These findings establish arithmetic reproducibility. They do not establish that every underlying experiment implements the intended scientific intervention.

---

# Part A — R4-C1

## A1. Data hygiene and holdout seal

### A1.1 Independent split reconstruction

I independently loaded the permitted training and development data, reconstructed normalized text keys using

```python
re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
```

and checked every `split.csv` index, normalized-key SHA-256 and binary label.

| Partition | Rows | Unique normalized keys | OOS rows |
|---|---:|---:|---:|
| `model_train` | 12,038 | 12,013 | 80 |
| `cal_fit` | 3,006 | 3,004 | 20 |
| `dev_val` | 3,100 | 3,100 | 100 |
| Combined training file | 15,044 | 15,017 | 100 |

All 15,044 training indices occur exactly once.

| Intersection | Shared normalized keys |
|---|---:|
| `model_train ∩ cal_fit` | **0** |
| `model_train ∩ dev_val` | **0** |
| `cal_fit ∩ dev_val` | **0** |

The training file contains 27 excess duplicate rows. They remain grouped within their assigned partition.

The permitted overlap manifest records zero train–confirmation and development–confirmation intersections. Those external intersections were not independently recalculated because doing so would require accessing the sealed confirmation data.

### A1.2 Access audit

Independent inspection covered `seal.py`, `run.py`, `authorization.py`, the main access record and all supplementary access-record files included in the development lock.

| Audit item | Result |
|---|---:|
| Main `audit_access.json` entries | 9,337 |
| Access-log files examined | 15 |
| Combined C1 access entries | 18,154 |
| Distinct authorized WAV paths in main run | 2,000 |
| Main-run denied parent-directory checks | 6,000 |
| Additional sanity-run denied parent checks | 9 |
| Prohibited holdout-path matches | **0** |
| Prohibited holdout opens observed | **0** |

The 6,000 main-run denials are exactly three parent-directory checks per authorized recording. The additional nine arise from the three-recording sanity check. No denial names a sealed speaker recording or confirmation artifact.

The main log records the `predev.json` write at entry 1,321, followed by its readback at entry 1,322. The first development-text open occurs at entry 1,324.

The authorization path requires an external trusted digest, the matching development lock, all gate and eligibility checks, explicit overlap attestation and a single-use authorization marker. The current lock has `eligible=false`, `external_attestation=NOT_VERIFIED` and `confirmation_execution=NOT_RUN`.

**C1-G0 data-hygiene verdict — PASS within the recorded development scope.** External signed holdout attestation remains outstanding.

---

## A2. Critical scientific check — What actually removed the verification hump?

### A2.1 R3 and R4 used materially different tasks

The mapping difference is confirmed by direct inspection of the earlier R3 implementation.

| Property | R3-P2 | R4-C1 |
|---|---|---|
| CLINC binary label | Membership in a predefined 75-intent semantic routing set | Sorted intent index modulo two |
| Speech binary label | Digit ≥5 | Digit parity |
| Local text representation | Character bigrams, 128 hashed features | Character 3–5 grams, 128 hashed features with TF-IDF |
| Calibration split | 30%, stratified by intent | 20%, grouped normalized keys and stratified by binary/OOS label |
| Verification cost | 0.22 | 0.35 |
| Channel-aware receiver's local information | Hard binary decision | 16 calibrated confidence bins |

Of the 150 CLINC ID intents, **70 change binary label** between the R3 and R4 definitions.

The R3 `views.py` implementation explicitly defines the semantic routing set and digit threshold. R4 `datafit.py` explicitly defines the alternating assignment and parity task.

This confirms that the R4 results cannot serve as an isolated cross-round ablation of local confidence.

### A2.2 What `by_state.csv` actually measures

The two local-only controls have the following verification rates.

| Receiver | \(p=.48\) | \(p=.44\) | \(p=.02\) |
|---|---:|---:|---:|
| Binary local-only | 0.000% | 0.000% | 0.000% |
| Continuous local-only | 32.700% | 32.700% | 32.700% |
| Channel-aware, continuous local, 3 bits | 39.808% | 39.630% | 0.000% |
| Channel-aware, continuous local, 5 bits | 39.988% | 37.925% | 0.000% |

Both local-only controls are channel-independent by construction.

Consequently, comparing the two local-only rows does not identify the effect of receiver confidence on the **channel-aware verification hump**.

### A2.3 Independent same-task, same-channel ablation

I reconstructed the hard-local channel-aware receiver from the frozen calibration sufficient masses in `calibration.pkl`, aggregating the 16 local bins into two sign bins while preserving the remote decision, verifier events, BSC, development observations and repetition code.

For each received Hamming weight, I enumerated its exact binomial likelihood and recomputed the minimum-risk verification decision. Development call probabilities were integrated against the same `raw.csv.gz` score population.

All four configurations selected \(p=.44\) as their calibration interior peak.

The following table reports the resulting development verification rates and the interior-minus-noisy-endpoint contrast.

| Local information | Cost | Bits | \(p=.48\) | \(p=.44\) | \(p=.02\) | Hump vs .48 |
|---|---:|---:|---:|---:|---:|---:|
| Binary | .35 | 3 | 12.184% | 47.755% | 0% | **+35.571 pp** |
| Continuous | .35 | 3 | 39.808% | 39.630% | 0% | **−0.178 pp** |
| Binary | .35 | 5 | 18.223% | 47.207% | 0% | **+28.984 pp** |
| Continuous | .35 | 5 | 39.988% | 37.925% | 0% | **−2.063 pp** |
| Binary | .22 | 3 | 100.000% | 85.827% | 0% | −14.173 pp |
| Continuous | .22 | 3 | 81.246% | 76.357% | 0% | −4.889 pp |
| Binary | .22 | 5 | 100.000% | 78.477% | 0% | −21.523 pp |
| Continuous | .22 | 5 | 81.041% | 72.740% | 0% | −8.301 pp |

The reported R4 continuous-receiver results are independently recovered.

**Scientific attribution**

- At the registered R4 cost, continuous local information reduces the noisy-endpoint hump by approximately **35.749 / 31.046 pp**.
- The binary-local receiver exhibits a large hump on the R4 task at that price.
- At the R3 price, both R4 receivers already verify heavily at the noisy endpoint. Even the binary-local receiver loses the hump.
- The changed label mapping, representation, calibration distribution and verification price jointly affect the decision geometry.

The R4 experiment therefore supplies genuine within-task evidence against robustness to confidence-aware deferral. It does not identify a unique, task-independent causal explanation for the R3-to-R4 change.

The additional binary-receiver and price calculations are independent post hoc diagnostics. They do not replace the registered R4 gates.

---

## A3. R3 parity and R4-REV causal attack

I independently reconstructed the R3 calibration and development decision tables from `archive_counts.csv`, enumerated channel observation likelihoods, and compared the resulting rates, risk gains and immediate gains against the archived R3 summary.

For the sequential attack, the unanimous probability is

\[
u_n(p)=(1-p)^n+p^n.
\]

For \(k\) unanimous events in \(t\) previous packets, the history likelihood is proportional to

\[
 {t\choose k}u_n(p)^k[1-u_n(p)]^{t-k}.
\]

I integrated the posterior-dependent Bayes action risk over these histories. For pilots, I additionally integrated the independent binomial pilot likelihood.

| \(L\) | R3 exact advantage, 3 bits | R3 exact advantage, 5 bits |
|---:|---:|---:|
| 1 | 0.005007089 | 0.005171772 |
| 10 | 0.003828514 | 0.003257057 |
| 50 | 0.002661319 | 0.002154029 |
| 200 | 0.001750266 | 0.001203874 |

The incremental 16-pilot benefits at \(L=50\) are:

- 3 bits — **0.000780197960**
- 5 bits — **0.000625091685**

All 102 `parity.csv` rows agree with their references within \(9.0484\times10^{-15}\).

The independent attack integration agrees with `attack.csv` within \(1.1103\times10^{-16}\). All six-decimal R4-REV values agree after rounding.

I also independently checked the soft-code received-word probabilities and the two-packet selective-observation Bayes risk for each of the six code/budget combinations. The second-packet exact-risk discrepancy was at most \(5.5512\times10^{-17}\).

**C1-G1 — PASS.**

The R3 empirical replay uses reconstructed aggregate sufficient statistics. It cannot prove that the original raw R3 training decisions were reproduced individually.

---

## A4. Verification hump, immediate equivalence and local-risk gain

The raw `exact/128/...` arrays were reconstructed using their catalog shapes and method order. I independently recomputed the paired 10,000-resample bootstrap results and supplementary paired TOST statistics.

Calibration selected \(p_3^*=p_5^*=0.48\). This was the only eligible state for the corresponding immediate-equivalence screen.

### A4.1 Registered core results

Positive risk gains favor the channel-aware policy. Hump values and immediate gains use percentage points.

| Code | Bits | Hump vs .48 | Hump vs .02 | Immediate gain | Risk gain vs binary | Risk gain vs continuous |
|---|---:|---:|---:|---:|---:|---:|
| Repetition | 3 | −0.177805 | 39.630355 | 0.113323 | 0.022334 | 0.007450 |
| Scalar | 3 | 0.624277 | 39.772706 | 0.113630 | 0.022329 | 0.007446 |
| JSCC | 3 | −0.177805 | 39.630355 | 0.113323 | 0.022334 | 0.007450 |
| Repetition | 5 | −2.062707 | 37.925416 | 0.207568 | 0.023908 | 0.009025 |
| Scalar | 5 | −1.849189 | 37.176369 | 0.197699 | 0.024152 | 0.009268 |
| JSCC | 5 | −2.062707 | 37.925416 | 0.207568 | 0.023908 | 0.009025 |

For repetition, simultaneous lower limits on the noisy-endpoint contrasts are **−1.291 / −3.182 pp**. The required +10 pp hump is decisively absent.

### A4.2 Immediate accuracy equivalence

| Bits | Immediate gain | 90% bootstrap CI, pp | 90% paired-t CI, pp | Nominal TOST |
|---:|---:|---:|---:|---|
| 3 | 0.113323 | [−0.020284, 0.245611] | [−0.020441, 0.247086] | PASS |
| 5 | 0.207568 | [0.002774, 0.410165] | [0.005107, 0.410030] | PASS |

Both nominal intervals lie inside the prespecified ±0.5 pp margin.

The supplementary 12-comparison Bonferroni-adjusted TOST \(p\)-values are approximately 0.00001239 and 0.105234. The five-bit claim fails this stronger diagnostic.

The distinction between equivalence within a tolerance and literal zero effect must be retained. The five-bit point estimate is positive.

### A4.3 Local-risk lower limits

| Bits | Binary gain | Simultaneous lower | Continuous gain | Simultaneous lower |
|---:|---:|---:|---:|---:|
| 3 | 0.022334 | 0.008036 | 0.007450 | 0.002502 |
| 5 | 0.023908 | 0.009779 | 0.009025 | 0.003646 |

Both continuous-local gains are positive, with positive lower limits. Neither reaches the required 0.010 effect size.

**C1-G2 — FAIL.**  
**C1-G3 — FAIL.** Nominal equivalence passes, but the continuous-local risk threshold fails at both budgets.

### A4.4 Capacity boundary

| Local capacity | Local accuracy | 3-bit mixture gain | 5-bit mixture gain |
|---|---:|---:|---:|
| 128 | 61.400% | 0.130315 | 0.148103 |
| 512 | 70.900% | 0.075372 | 0.088054 |
| 2,048 | 81.500% | 0.036285 | 0.042607 |
| Full | 90.200% | −0.000336 | −0.000450 |

Remote accuracy is 90.2667%. Verifier accuracy is 94.8667%.

The full local representation leaves a 0.0667 pp remote–local accuracy difference. Communication has slightly negative mixture gain at that tested capacity.

This is credible evidence of an asymmetry-dependent benefit. The four sampled capacities do not identify a precise crossover point.

### A4.5 Soft forward interfaces

The optimization file contains 120 restarts, comprising 30 for each scalar/JSCC and budget combination.

The selected JSCC codewords are:

- 3 bits — `{3, 4}`
- 5 bits — `{13, 18}`

Both pairs are bitwise complements. The resulting interface is equivalent to repetition up to a fixed XOR mask.

The scalar codes use four distinct words and retain the failure against the noisy endpoint and continuous-local threshold.

The outcome supports a statement about the best achieved optimization solutions. Global optimality remains unestablished.

**C1-G6 — FAIL.**

---

## A5. Exact CSI versus zero-pilot causal sequential CSI

I independently aggregated the seven-state paired block records in `raw.csv.gz` and verified `blocks.csv`, `boundary.csv`, `paired_csi.csv` and `grid_intervals.csv`.

### A5.1 Unconstrained repetition versus FullObs

| \(L\) | Blocks | 3-bit advantage | Simultaneous lower | 5-bit advantage | Simultaneous lower |
|---:|---:|---:|---:|---:|---:|
| 1 | 3,000 | 0.013162 | 0.007782 | 0.010817 | 0.006241 |
| 10 | 300 | 0.011521 | 0.006923 | 0.007436 | 0.003127 |
| 50 | 60 | 0.004738 | 0.000871 | 0.004424 | 0.001029 |
| 200 | 15 | 0.002186 | −0.000002 | 0.002602 | −0.000560 |

The finite-block advantage declines strongly as causal evidence accumulates.

At \(L=50\), even the unconstrained same-code comparison is below the 0.005 threshold at both budgets.

### A5.2 Primary matched-verification comparison

| Bits | Strongest matched blind comparator | Gain | Simultaneous lower |
|---:|---|---:|---:|
| 3 | Repetition FullObs | 0.001190476 | −0.002904762 |
| 5 | Repetition unanimity filter | 0.002666667 | −0.000984167 |

All required paired call-volume checks passed.

The five-bit strongest matched comparator is the unanimity filter. Substituting the same-code FullObs comparison would overstate the registered result.

For scalar coding, the corresponding matched gains are approximately 0.000810 at both budgets. Complementary JSCC reproduces the repetition result.

### A5.3 Causality and information accounting

Inspection of `sequential.py` confirms that:

- Current decisions use the existing prior and current received information.
- The verifier value is selected only for called observations.
- Noncalled observations marginalize over the verifier value.
- Posterior updating follows the current decision.
- The true target enters evaluation after decoding.
- Block call quotas are scheduled by cumulative rounding without observing future packet outcomes.

The matched quota rule remains a feasible heuristic without an optimality proof.

The exact-CSI arm has external state knowledge. Its three-bit metadata requirement, if digitally signaled separately, is recorded. The unconstrained exact-CSI advantage is therefore an upper benchmark for the charged comparison.

**C1-G4 — FAIL.**

---

## A6. Charged pilot audit

For the registered shuffled repetition comparison, positive values favor pilots.

- Reallocation compares against extra redundancy at total \(nL+M\) channel uses.
- Deduction retains total \(nL\) and removes payload capacity to accommodate the pilots.

### A6.1 Complete 12-cell grid

| \(L\) | \(M\) | Reallocate 3 | Reallocate 5 | Deduct 3 | Deduct 5 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | −0.041217 | −0.028762 | Infeasible | Infeasible |
| 1 | 16 | −0.056436 | −0.042864 | Infeasible | Infeasible |
| 1 | 32 | −0.074836 | −0.056083 | Infeasible | Infeasible |
| 10 | 8 | −0.005210 | −0.002814 | −0.012479 | −0.006786 |
| 10 | 16 | −0.011329 | −0.005788 | −0.023360 | −0.013507 |
| 10 | 32 | −0.018779 | −0.011193 | Infeasible | −0.036143 |
| 50 | 8 | −0.001862 | −0.000350 | −0.001981 | −0.001864 |
| 50 | 16 | −0.002048 | −0.000917 | −0.004095 | −0.003681 |
| 50 | 32 | −0.003029 | −0.002560 | −0.010817 | −0.006076 |
| 200 | 8 | −0.000152 | −0.000350 | −0.001140 | −0.000545 |
| 200 | 16 | **+0.000321** | −0.000519 | −0.001783 | −0.000645 |
| 200 | 32 | −0.000521 | **+0.000074** | −0.002574 | −0.001898 |

### A6.2 Exact win/loss counts

| Comparison | Wins | Losses | Ties | Infeasible |
|---|---:|---:|---:|---:|
| Reallocate, 3 bits | 1 | 11 | 0 | 0 |
| Reallocate, 5 bits | 1 | 11 | 0 | 0 |
| **Reallocate, pooled** | **2** | **22** | **0** | **0** |
| Deduct, 3 bits | 0 | 8 | 0 | 4 |
| Deduct, 5 bits | 0 | 9 | 0 | 3 |
| **Deduct, pooled** | **0** | **17** | **0** | **7** |

Across both accounting schemes, the registered repetition pilot arm wins **2 of 41 feasible comparisons**.

The two positive reallocation cells occur at \(L=200\), where only 15 independent development blocks exist. Their simultaneous lower limits are −0.001980 and −0.001727.

Neither positive cell establishes a reliable benefit.

Across all 216 `pilot_grid.csv` rows, including soft codes, clustered traffic and matched variants, the same-code reallocation comparison produces 15 positive and 201 negative results. These rows are strongly dependent and should not be interpreted as independent statistical trials.

### A6.3 Primary \(M=16,L=50\) result

| Bits | Total uses | Pilot risk | Reallocation risk | Matched gain vs strongest blind | Matched lower |
|---:|---:|---:|---:|---:|---:|
| 3 | 166 | 0.246436 | 0.244388 | −0.002952 | −0.007228 |
| 5 | 266 | 0.226145 | 0.225229 | −0.001143 | −0.005247 |

The fast-fading \(L=1,M=16\) comparison is particularly adverse, with losses of 0.056436 and 0.042864.

**C1-G5 — FAIL.**

---

## A7. AWGN and traffic-order boundary checks

### A7.1 Equal-energy AWGN

At \(L=50\):

| Bits | Signal | Exact-CSI risk | FullObs risk | FullObs minus exact |
|---:|---|---:|---:|---:|
| 3 | BPSK | 0.227779 | 0.227857 | +0.000079 |
| 3 | Continuous amplitude | 0.238400 | 0.238260 | −0.000140 |
| 5 | BPSK | 0.208252 | 0.208355 | +0.000102 |
| 5 | Continuous amplitude | 0.218333 | 0.218433 | +0.000100 |

The AWGN waveform construction satisfies the equal-energy constraint by combining orthogonal components with squared coefficients summing to one.

The continuous-amplitude peak powers are approximately 2.5 and 3.0, versus unit BPSK peak power.

BPSK performs better under both tested budgets. The analog receiver uses a finite-bin conditional-mean approximation, and the transmitters do not share a common peak-power constraint. General analog-versus-digital optimality cannot be inferred.

### A7.2 Traffic ordering

Weighted aggregation of the 3,100-packet stress records reproduces:

| Quantity | Shuffled | Clustered |
|---|---:|---:|
| Adjacent intent agreement | 0.7744% | 95.1597% |
| 3-bit FullObs MSE, \(L=50\) | 0.00473444 | 0.00484251 |
| 5-bit FullObs MSE, \(L=50\) | 0.00302676 | 0.00314387 |

This establishes slight deterioration on the evaluated ordering. It does not establish widespread spurious channel-change detection.

---

## A8. Speech LOSO and the Lucas failure

### A8.1 Fold integrity

I independently extracted the stored fitting, calibration and evaluation index arrays from the four speaker model records and checked them against the authorized four-speaker manifest.

All four folds contain:

- 1,200 fitting utterances.
- 300 calibration utterances.
- 500 held-out development utterances.
- No intersection between the held-out speaker and the fitting/calibration speakers.

Each fold accounts for all 2,000 authorized development recordings.

### A8.2 Independent per-speaker reconstruction

| Speaker | Bits | Hump pp | Gain vs continuous local | Gain vs blind | Deferred verifier accuracy |
|---|---:|---:|---:|---:|---:|
| george | 3 | −7.71 | 0.13073 | 0.01060 | 81.74% |
| jackson | 3 | −10.15 | 0.14827 | 0.00437 | 79.62% |
| lucas | 3 | +2.38 | **−0.06221** | 0.00454 | **59.67%** |
| nicolas | 3 | −1.40 | 0.17051 | 0.01119 | 77.72% |
| Overall | 3 | −4.22 | 0.09683 | 0.00768 | 74.89% |
| george | 5 | −8.72 | 0.14888 | 0.00124 | 81.70% |
| jackson | 5 | −12.23 | 0.16554 | 0.00064 | 79.69% |
| lucas | 5 | +3.95 | **−0.05432** | 0.00439 | **59.61%** |
| nicolas | 5 | −4.89 | 0.19440 | 0.00824 | 77.75% |
| Overall | 5 | −5.47 | 0.11363 | 0.00363 | 75.00% |

All four speakers have positive exact-versus-blind risk contrasts at both budgets. The hump criterion fails.

### A8.3 Why Lucas loses

The Lucas failure is a pronounced speaker-transfer failure affecting the remote and verifier models.

| Lucas fold | Local accuracy | Remote accuracy | Verifier accuracy |
|---|---:|---:|---:|
| Inner calibration | 70.0% | 96.33% | 99.0% |
| Held-out Lucas | 57.2% | **55.0%** | **64.2%** |

The most revealing finding is the remote classifier's near-collapse to the even-digit class.

- On 250 even Lucas utterances, the remote classifier predicts odd on **0%**.
- On 250 odd Lucas utterances, it predicts odd on only **10%**.

The remote classifier therefore predicts even for 475 of 500 utterances.

The receiver's calibration assumptions about remote reliability are badly violated.

#### Risk decomposition

| Lucas quantity | Continuous local | Aware 3-bit | Aware 5-bit |
|---|---:|---:|---:|
| Verification rate | 8.200% | 22.496% | 19.269% |
| Final classification error | 0.414000 | 0.426173 | 0.429572 |
| Verification cost contribution | 0.028700 | 0.078738 | 0.067443 |
| Total risk | **0.442700** | **0.504911** | **0.497015** |

Both increased classification error and increased verification expenditure contribute to the loss.

For 3 bits, the extra verification cost contributes approximately 0.05004 of the total 0.06221 disadvantage. For 5 bits, it contributes approximately 0.03874 of the 0.05432 disadvantage.

The class-conditional local-risk gains are also strongly asymmetric.

| Lucas class | 3-bit gain | 5-bit gain |
|---|---:|---:|
| Even | +0.338955 | +0.374869 |
| Odd | **−0.463376** | **−0.483500** |

The aware receiver loses to local deferral at all seven evaluated channel states for both budgets.

**Failure attribution:** The principal evidence supports severe speaker-dependent remote bias, transfer miscalibration and insufficient verifier reliability on deferred examples. The small positive blind-CSI contrasts do not remedy the underlying acoustic classification failure.

**C1-G7 — FAIL.** The positive blind-baseline component passes independently. The verification hump and robust local-gain requirements do not.

---

## A9. OOS verification and convergence warning

### A9.1 Independent prior-standardized reconstruction

The frozen verification price is

\[
c_{\mathrm{OOS}}=0.039973630190672925,
\]

which lies strictly inside the required interval \((0,1/11)\).

Calibration contains only 20 OOS positives. The policy uses class-conditional shrinkage with 20 pseudo-observations.

I independently recomputed the best nonverifying comparator, prior-weighted risks, verification volumes, OOS false-acceptance rates and stratified bootstrap lower limits.

| Prior | Bits | Calls | Gain | Simultaneous lower | FAR | Comparator FAR |
|---|---:|---:|---:|---:|---:|---:|
| Natural | 3 | 16.339% | 0.000674 | −0.001634 | 56.206% | 72.176% |
| Operational | 3 | 65.225% | 0.013712 | +0.001718 | 19.568% | 35.025% |
| Mismatch | 3 | 20.204% | **−0.010936** | −0.028332 | 56.206% | 36.000% |
| Natural | 5 | 15.135% | 0.000587 | −0.001640 | 55.986% | 69.656% |
| Operational | 5 | 60.940% | 0.014080 | +0.002303 | 20.737% | 37.024% |
| Mismatch | 5 | 19.169% | **−0.010035** | −0.028455 | 55.986% | 36.000% |

The best nonverifying comparator is Bayes for both matched priors and local-only for the mismatched deployment.

The mismatch test keeps the natural policy fixed while evaluating under 15% OOS prevalence. Its FAR deteriorates by approximately 20 pp versus the selected comparator.

### A9.2 Independent convergence diagnostic

`dev.log` records a Liblinear convergence warning during the 128-feature training stage.

I independently reconstructed the training and calibration partitions and repeated the novelty-SVM convergence diagnostic using the registered feature construction, regularization, class weighting and random seed.

| Diagnostic | Recomputed |
|---|---:|
| Frozen iteration count | 1,000 |
| Extended-fit convergence iteration | 2,729 |
| Maximum calibration decision-score difference | 0.0153152121421 |
| Calibration threshold crossings | 1 |
| Development rescoring with extended fit | NOT_RUN |

The diagnostic exactly reproduces `convergence.json`.

The warning concerns the novelty model used in OOS evaluation. It does not directly invalidate the balanced classification results.

The registered G8 verdict is evaluated on the original frozen fit. Both matched priors satisfy the literal point-estimate gate. The warning and small natural-prior gain leave uncertainty about sensitivity to solver convergence.

**C1-G8 — PASS under the registered matched-prior point criteria.**

The mismatch stress test fails. A convergence-robust development result has not been established, and the natural-prior simultaneous gain bounds include zero.

---

## A10. Resource ledger and prospective power

### A10.1 Resource accounting

| Ledger category | Rows |
|---|---:|
| Random traffic | 579 |
| Clustered traffic | 331 |
| Exact analytical policies | 100 |
| Sequential speech policies | 24 |
| OOS policies | 4 |
| **Total** | **1,038** |

I verified payload-plus-pilot totals, expected compute arithmetic, the consistency of corresponding resource tables and recorded call volumes.

The seven infeasible deduction configurations are correctly identified.

The CPU timings are amortized computational accounting. They do not demonstrate deployed radio synchronization, propagation, queueing or verifier-service latency.

### A10.2 Prospective power

The independent calculation reproduces:

| Quantity | Result |
|---|---:|
| Registered power calculations | 342 |
| At or above 80% | 330 |
| Below 80% | **12** |
| Minimum projected power | **0.004621724** |

The shortfalls include speech local-gain and hump contrasts, OOS FAR contrasts and operational-prior gain contrasts.

These projections use the registered nominal confirmation sample counts and conditional development variance. Two prospective speech clusters provide especially weak population-level power.

**Confirmation power requirement — FAIL.**

---

## A11. Final C1 gate ruling

| Gate | Report | Independent verdict | Reason |
|---|---|---|---|
| C1-G0 | PASS | **PASS** | Zero development overlap, valid access evidence and consistent ledger |
| C1-G1 | PASS | **PASS** | R3 theory, empirical sufficient-statistic replay and causal formulas reproduce |
| C1-G2 | FAIL | **FAIL** | No required noisy-endpoint hump |
| C1-G3 | FAIL | **FAIL** | Nominal equivalence passes, continuous-local gains miss 0.010 |
| C1-G4 | FAIL | **FAIL** | Matched CSI advantages below 0.005 with negative lower limits |
| C1-G5 | FAIL | **FAIL** | Charged primary pilots lose at both budgets |
| C1-G6 | FAIL | **FAIL** | Optimized soft interfaces do not rescue the results |
| C1-G7 | FAIL | **FAIL** | Speech hump fails and Lucas loses materially to local deferral |
| C1-G8 | PASS | **PASS, qualified** | Matched-prior point criteria pass, mismatch and uncertainty remain adverse |

### Hypothesis-level decisions

**Hypothesis C1-A — FAIL.**

The core verification hump does not survive continuous local information at the registered price. The risk reduction misses the prespecified effect size, and speech fails to reproduce the proposed mechanism.

**Hypothesis C1-B — FAIL.**

A free exact-CSI advantage exists over sufficiently short blocks. It falls below the primary threshold at \(L=50\), weakens further under matched call volume and reverses under the charged primary comparison.

The positive speech blind-baseline component is independently confirmed. It is insufficient to rescue C1-B.

**C1 confirmation release — BLOCKED.**

---

# Part B — R4-C3

## B1. GPU runtime, access audit and experimental accounting

### B1.1 Recorded GPU use

The start records identify the same NVIDIA A800-SXM4-80GB device UUID for both GPU phases, with 60,464 MiB available at each preflight check. The launcher selects GPU 1.

| Phase | Recorded seconds |
|---|---:|
| Live collection, including loading, warmup and pauses | 356.093522616 |
| Fresh renderer and DINO scoring | 89.662510826 |
| **Combined timed GPU phases** | **445.756033442** |
| Combined GPU minutes | **7.429267224** |
| Combined enclosing process-wall intervals | 459.643174887 |
| Final revised CPU analysis | 91.953518698 |

The independently summed duration of the 3,000 recorded live episodes is **344.130107404 seconds**.

The difference from the 356.093522616-second live phase is consistent with setup, warmup, inter-session pauses and surrounding work.

The start/end wall-clock difference for the live process is 356.093530178 seconds, agreeing with its monotonic phase timer to approximately eight microseconds.

The recorded 445.76 GPU-seconds is correctly rounded.

| Budget | Ruling |
|---|---|
| 600-second development GPU budget | PASS |
| 720-second numerical rehearsal cap | PASS |
| Complete frozen confirmation-workflow rehearsal | **FAIL** |

The 445.756-second value is the sum of the logged timed phases. It is not an independently instrumented measure of CUDA kernel occupancy.

### B1.2 Access records

| Item | Recomputed |
|---|---:|
| C3 audit process records | 16 |
| Recorded open events | 42,988 |
| Recorded diffusion-seed calls | 1,057 |
| Distinct diffusion seeds | 48 |
| Minimum / maximum seed | 0 / 47 |
| Confirmation seeds observed | **0** |
| Blocked accesses | **0** |
| Locked BBH confirmation opens observed | **0** |

`guard.py` rejects locked BBH filenames and validates each diffusion seed against `range(48)`.

The archived R2 GPU profile contains exactly development seeds 0–47. The fresh score and evaluation records remain within the authorized development population.

`auth.py` contains no pinned authorization digest and explicitly denies release in the current development build.

The C3 access log is deliberately excluded from the retrospective lock so that the exit hook can append records. It is useful application-level evidence, with weaker tamper resistance than an independently signed system audit trail.

---

## B2. Independent live timing reconstruction

### B2.1 Episode counts

There are exactly 3,000 distinct `(task, session, episode)` combinations.

Each of the five sessions contains:

- 200 SD1.5 episodes.
- 200 shuffled-object episodes.
- 200 arithmetic episodes.

Each task/session combination contains 50 trials in each of the four registered workload patterns.

The audit identified no duplicate episode keys.

### B2.2 Duration quantiles and deadline misses

All values below were calculated directly from `duration_ns`.

| Task | Episodes | Deadline ms | p50 ms | p90 ms | p95 ms | p99 ms | Misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| SD1.5 | 1,000 | 351.481237 | 340.726808 | 345.266751 | 345.610638 | 346.116858 | 0/1,000 |
| SHUFF7 | 1,000 | 1.635047 | 1.585687 | 1.647433 | 1.664442 | 1.709491 | 165/1,000 |
| ARITH2 | 1,000 | 2.125757 | 2.047348 | 2.122370 | 2.131982 | 2.147747 | 73/1,000 |

Live miss rates are **0.0%, 16.5% and 7.3%**, respectively.

All recorded miss indicators agree with direct comparison of duration and deadline.

### B2.3 Step timing

Each step was reconstructed by summing dispatch, preparation and compute time, then subtracting the separately recorded repair charge once at the repair step.

| Task | B1 ms | B2 ms | B3 ms | B4 ms |
|---|---:|---:|---:|---:|
| SD1.5 | 20.198714 | 34.314244 | 48.552955 | 62.192379 |
| SHUFF7 | 0.131436 | 0.135124 | 0.152800 | 0.154225 |
| ARITH2 | 0.176969 | 0.189958 | 0.199986 | 0.211558 |

| Task | B1 ratio | B2 ratio | B3 ratio | B4 ratio |
|---|---:|---:|---:|---:|
| SD1.5 | 1.000000 | 1.698833 | 2.403765 | 3.079027 |
| SHUFF7 | 1.000000 | 1.028063 | 1.162547 | 1.173389 |
| ARITH2 | 1.000000 | 1.073400 | 1.130063 | 1.195453 |

### B2.4 Transition and repair counts

| Task | Recorded steps | B2→B1 | B3→B1 | B4→B1 | Repairs |
|---|---:|---:|---:|---:|---:|
| SD1.5 | 9,687 | 250 | 500 | 250 | 250 |
| SHUFF7 | 9,534 | 250 | 498 | 250 | 244 |
| ARITH2 | 10,146 | 249 | 500 | 250 | 250 |
| **Total** | **29,367** | **749** | **1,498** | **750** | **744** |

The reported per-session quantiles, component medians and raw/normalized lag-one correlations also reproduce.

The traces contain real consecutive heterogeneous workloads. Their preservation is valuable. The SD trajectory defect in Section B4 limits their interpretation as valid diffusion inference.

---

## B3. Critical check 1 — Why did batching ratios and exact completion change?

### B3.1 R2 versus R4 measured timing

I independently recalculated the R2 medians from the archived individual timing samples.

| Batch | R2 eager ms | R4 live ms | R2 ratio | R4 ratio |
|---|---:|---:|---:|---:|
| B1 | 25.853101 | 20.198714 | 1.0000 | 1.0000 |
| B2 | 37.045426 | 34.314244 | 1.4329 | 1.6988 |
| B3 | 50.751570 | 48.552955 | 1.9631 | 2.4038 |
| B4 | 62.692344 | 62.192379 | 2.4249 | 3.0790 |

The key observation is that B1 becomes approximately **21.87% faster**, whereas B4 becomes only approximately **0.80% faster**.

The growth in the relative batching ratio is driven primarily by the reduction in the B1 denominator.

Relevant implementation differences include:

- R2 executes eager UNet calls.
- R4 uses CUDA Graph capture and replay.
- R4 uses channels-last model and latent layouts.
- R4 uses a different conditioning-copy and dispatch path.
- R4 precomputes the CLIP prompt bank outside the timed episode.
- R4 uses heterogeneous live episodes with additional synchronization.
- R4 contains the incorrect DDIM state update documented below.

The results are compatible with reduced small-batch dispatch overhead under graph replay. The repository does not contain a controlled eager-versus-graph experiment holding all other factors constant, so an exact speedup attribution to CUDA Graphs alone is unsupported.

### B3.2 Deadline slack changed substantially

Both experiments use the same nominal deadline, 351.4812365 ms.

| Component | R2 | R4 |
|---|---:|---:|
| Setup | 4.501307 ms | 0.110886 ms |
| B1 service | 25.853101 ms | 20.198714 ms |
| Terminal decode | 36.679138 ms | 52.648639 ms |
| Approximate B1-equivalent budget | 12.0025 | 14.7891 |

The R4 increase in effective B1-equivalent capacity is approximately 23.2%.

However, packet arrivals remain at the archived wall-clock times. R4's available post-arrival B1 steps, before scheduler charges, are approximately:

\[
6.892,\quad 5.612,\quad 3.052,\quad 1.772.
\]

They differ from R2's approximately \(6,5,3,2\) post-arrival opportunities.

Thus the largest changes include both increased total compute capacity and altered discrete completion boundaries. The final arrival actually leaves fewer than two nominal B1 services.

### B3.3 Independent deterministic DP counterfactual

I applied the archived exact completion DP to alternative timing configurations in memory, retaining the four absolute arrival times where indicated and using \(q=.85\).

| Timing configuration | Uniform gain | Skewed gain |
|---|---:|---:|
| Original R2 service, setup and decode | **8.7500 pp** | 6.6250 pp |
| R4 batch services, R2 setup and decode | 0.0000 pp | 0.0000 pp |
| R2 batch services, R4 setup and decode | 0.0000 pp | 0.0000 pp |
| R4 service, setup, decode and archived arrivals | **7.8125 pp** | **8.7500 pp** |
| R4 services with a rescaled 12-step deadline and arrival slots | 4.3750 pp | 3.3125 pp |

The counterfactuals use deterministic medians and exhaustive completion optimization. They are diagnostics of scheduling geometry.

They show that the R4 service change alone does not yield the reported 19.300 pp advantage under the R2 optimizer.

### B3.4 Exact reconstruction of the reported 19.300 pp

The R4 nominal uniform exact-completion records have the following structure.

| True regime | Forecast | Episodes | Blind completion | Aware completion |
|---|---|---:|---:|---:|
| Early | Early | 424 | 50% | 100% |
| Early | Late | 72 | 50% | 50% |
| Late | Early | 76 | 50% | 25% |
| Late | Late | 428 | 50% | 50% |

The entire uniform gain is therefore

\[
\frac{424(1-.5)+76(.25-.5)}{1000}
=0.193.
\]

The skewed gain is

\[
\frac{424(1-.65)+76(.40-.65)}{1000}
=0.1294.
\]

This exactly explains the reported **+19.300 / +12.940 pp**.

Analysis of the saved plans shows that the nominal blind exact-completion policy speculates mainly on two branches, using masks such as `33333` and `333333`. The early-forecast policy begins with three four-branch batches, represented by `fff`.

### B3.5 Independent blind-schedule challenge

I independently evaluated a simple causal blind rule using the same held-out ordered service residuals, leave-one-session-out batch medians, setup, decode, stop and recorded planner charges:

1. Run three B4 batches while no packet has arrived.
2. Continue the first-priority branch if the packet remains absent.
3. After arrival, finish the received branch whenever feasible.

The rule receives no forecast and no future packet information.

| Action prior | Reported blind | Independent blind diagnostic | Reported aware | Residual gain |
|---|---:|---:|---:|---:|
| Uniform | 50.000% | **62.200%** | 69.300% | **7.100 pp** |
| Skewed | 65.000% | **69.760%** | 77.940% | **8.180 pp** |

The independent rule completes all four possible actions on the 496 early episodes and the top-priority action on the 504 late episodes.

This diagnostic was constructed during the audit. It is not a preregistered replacement comparator and carries no selection-adjusted confidence interval.

Nevertheless, its existence demonstrates that the reported forecast-blind portfolio is materially suboptimal for exact completion.

**Critical-check ruling:** The R4 exact-completion jump reflects changed service geometry, discrete deadline boundaries and an inferior blind scheduling choice. The evidence does not support attributing the jump to CUDA Graph acceleration or reward curvature alone.

---

## B4. Critical check 2 — Exact cause of the DINOv2 discrepancy

**Severity: CRITICAL**

### B4.1 Independently reconstructed quality curves

I independently aggregated the archived `F_dino` values and all 1,536 fresh preview measurements.

| Step | Archived R2 DINO | Fresh R4 DINO | Fresh minus archived |
|---:|---:|---:|---:|
| 1 | 0.099470 | 0.270273 | +0.170803 |
| 2 | 0.365798 | 0.297970 | −0.067828 |
| 3 | 0.666379 | 0.399331 | −0.267047 |
| 4 | 0.819911 | 0.487686 | −0.332225 |
| 5 | **0.906325** | **0.569625** | **−0.336700** |
| 6 | 0.967097 | 0.747674 | −0.219423 |
| 7 | 0.995331 | 0.942504 | −0.052827 |
| 8 | 1.000000 | 1.000000 | approximately 0 |

The paired step-five correlation across 192 seed/action combinations is approximately **0.09453**.

The discrepancy is systematic across all four action prompts.

### B4.2 The decisive source-code defect

The archived R2 implementation, `experiments/R2-P3_speculative_trees/measure.py`, lines 88–98, uses the standard deterministic DDIM progression:

```python
clean = (x.float() - b[k] * eps) / a[k]
return (a[k+1] * clean + b[k+1] * eps).half(), clean.half()
```

In R4-C3 `live.py`, lines 33–37, the arrays are constructed as follows:

```python
self.a = alpha.sqrt()
self.b = (1-alpha).sqrt()
self.next_a = torch.cat([self.a, final_a])
self.next_b = torch.cat([self.b, final_b])
```

The final scalar expressions have been abbreviated here for readability.

The crucial detail is that the arrays still begin at the current coefficient. They have not been shifted.

Lines 69–72 then index both coefficient pairs using the same `k`:

```python
def coeff(v):
    return torch.stack([v[k] for k in steps]).view(-1,1,1,1)

pred = (lat.float() - coeff(self.b) * eps) / coeff(self.a)
return (coeff(self.next_a) * pred
        + coeff(self.next_b) * eps).half(), pred.half()
```

For all executed \(k=0,\ldots,7\),

\[
\text{next\_a}[k]=a_k,\qquad
\text{next\_b}[k]=b_k.
\]

Therefore, in exact arithmetic,

\[
\hat x_0=\frac{x_k-b_k\epsilon_\theta}{a_k},
\]

and the implemented successor is

\[
\begin{aligned}
x_{k+1}^{\mathrm{R4}}
&=a_k\hat x_0+b_k\epsilon_\theta\\
&=a_k\frac{x_k-b_k\epsilon_\theta}{a_k}
+b_k\epsilon_\theta\\
&=x_k.
\end{aligned}
\]

The correct deterministic step requires

\[
x_{k+1}^{\mathrm{DDIM}}
=a_{k+1}\hat x_0+b_{k+1}\epsilon_\theta.
\]

The appended final coefficient is never reached through the current indexing.

An independent CPU algebraic test using the recorded scaled-linear scheduler configuration confirms the identity cancellation. Floating-point rounding does not turn the incorrect recurrence into a valid diffusion transition.

### B4.3 Why the defect affects both live and fresh results

`fresh.py`, lines 24–30, repeatedly executes:

```python
state, x = model.advance(*model.prepare(...))
latent.append(x)
```

The stored preview `x` is the predicted clean sample. The recurrent `state` suffers from the defective update.

Consequently, the UNet evaluates a sequence of decreasing timesteps against a latent that remains approximately its previous value, instead of receiving a properly advanced DDIM state.

The same `Renderer.advance()` method is used in live mixed-branch execution.

This is a concrete algorithmic defect affecting the generated trajectories.

### B4.4 Secondary implementation differences

The following differences are also present:

| Component | R2 | R4 |
|---|---|---|
| UNet rollout batch | 8 | 4 in fresh scoring |
| Guidance arithmetic | Explicit FP32 conversion before CFG | CFG performed on graph output before promotion |
| Layout | Standard eager | Channels-last, CUDA Graph |
| Final image reference | Final DDIM successor | Final predicted-clean preview |
| DINO preprocessing | Resize 256, center crop 224, clamp after interpolation | Same resize/crop, no second clamp |
| VAE/DINO scoring batch | 4 | 16 |

Both implementations use the same scheduler timesteps, prompts, CFG scale, nominal image resolution, ImageNet normalization and normalized DINOv2-with-registers CLS cosine.

The indexing defect provides a direct mathematical explanation for incompatible trajectories. The remaining differences prevent an exact quantitative decomposition of the 0.336700 step-five gap without a corrected GPU rerun.

### B4.5 Consequences for the reported results

- The archived-score policy calculations remain numerically reproducible.
- The live GPU traces contain real UNet and VAE workloads.
- The live SD renderer does not implement a correct recurrent DDIM rollout.
- The fresh DINO curve cannot validate the intended preview process.
- The fresh step-eight score of one follows from comparison with its own final preview. It provides no evidence of correct denoising.
- The fresh-rescore SLA gains of 6.056772 / 2.742076 pp reproduce mechanically but cannot serve as a valid independent fidelity sensitivity result.

A future correction must align the successor coefficients with \(k+1\), verify step-level latent parity against a trusted implementation, make the final reference convention explicit and repeat the affected development measurements under a newly frozen workflow.

**No correction or GPU rerun was performed during this read-only audit.**

---

## B5. Independent policy utility and uncertainty reconstruction

### B5.1 Raw records

| Evaluation source | Rows |
|---|---:|
| SD1.5 | 108,000 |
| SHUFF7 | 48,000 |
| ARITH2 | 46,000 |
| **Total** | **202,000** |

All 202 evaluated metric/prior/deadline/forecast groups contain exactly 1,000 distinct session/episode keys.

I independently reconstructed:

- Archived true-preview score arrays.
- Four training-fold SLA thresholds.
- Finite power transformations.
- Exact completion utility.
- BBH prefix utilities.
- Action-prior integration.
- Deadline miss masking.
- Forecast and arrival draws.
- Nominal and stress-grid gains.
- The paired session/episode bootstrap.

The reconstructed SLA thresholds are approximately:

\[
0.99890143,\quad
0.99882433,\quad
0.99890143,\quad
0.99894925.
\]

Because these thresholds lie very close to one, the finite SLA function has a maximum attainable utility around 0.51. Reported SLA percentages must be described as imposed sigmoid utility, not literal observed customer-acceptance rates.

### B5.2 Primary gains

| Metric | Prior | Blind % | Aware % | Gain pp | Simultaneous 95% band, pp |
|---|---|---:|---:|---:|---|
| \(\gamma=1\) | Uniform | 97.095 | 97.446 | 0.350893 | [−0.080, 0.782] |
| \(\gamma=1\) | Skewed | 97.299 | 97.595 | 0.296265 | [−0.133, 0.725] |
| SLA | Uniform | 35.969 | 39.332 | **3.362682** | [2.001, 4.724] |
| SLA | Skewed | 40.274 | 42.747 | **2.472717** | [1.785, 3.161] |
| Exact completion | Uniform | 50.000 | 69.300 | **19.300000** | Exploratory |
| Exact completion | Skewed | 65.000 | 77.940 | **12.940000** | Exploratory |
| SHUFF7 full | Uniform | 97.325 | 97.325 | **0.000000** | [0, 0] |
| SHUFF7 full | Skewed | 97.460 | 97.460 | **0.000000** | [0, 0] |
| Arithmetic root | Uniform | 94.700 | 94.750 | **0.050000** | [−0.629, 0.729] |
| Arithmetic root | Skewed | 94.685 | 94.685 | **0.000000** | [0, 0] |

The simultaneous bootstrap critical value is independently reproduced as **3.1435982363054342**.

The two \(\gamma=1\) upper bounds exceed the 0.5 pp limit. Low-curvature equivalence is therefore unproven.

The SLA point estimates and even their simultaneous upper limits fall below the required five-percentage-point blind advantage.

### B5.3 SLA versus correction policies

| Comparator | Uniform gain pp | Skewed gain pp |
|---|---:|---:|
| Forecast-Blind-Stochastic | 3.362682 | 2.472717 |
| Rolling-Horizon-Stochastic | 3.636138 | 3.303451 |
| Mixed-Tree-Plus-Repair | 3.624829 | 2.472717 |
| Early-Stop-Best-Preview | 3.538939 | 3.351731 |

The skewed-prior mixed-policy comparison also misses the required 3 pp correction-policy threshold.

### B5.4 Exploratory curvature sweep

| Utility | Uniform gain pp | Skewed gain pp |
|---|---:|---:|
| \(\gamma=.5\) | 0.205872 | 0.162188 |
| \(\gamma=1\) | 0.350893 | 0.296265 |
| \(\gamma=2\) | 0.586943 | 0.569865 |
| \(\gamma=4\) | 0.963847 | 0.460670 |
| \(\gamma=8\) | 3.225663 | 1.351292 |
| \(\gamma=16\) | 2.580391 | 4.803385 |
| \(\gamma=32\) | 6.251921 | 4.766766 |
| \(\gamma=64\) | 4.802718 | 5.499211 |
| Exact | 19.300000 | 12.940000 |

The gain is nonmonotonic in curvature. No finite tested power reaches 5 pp under both priors.

A universal critical exponent or monotone reward-curvature law is unsupported.

---

## B6. Critical check 3 — Genuine BBH execution and blind saturation

### B6.1 Independent target verification

I independently parsed the two permitted 150-instance BBH development files.

For SHUFF7, I reconstructed the initial assignment, applied the ordered swaps and checked the decoded full permutation and query answer against the recorded target.

For ARITH2, I independently evaluated the expression trees using integer arithmetic and checked the terminal result against each development target.

All 150 final SHUFF7 assignments and all 150 arithmetic answers agree.

### B6.2 Prefix table

Each entry is the number of correct development programs out of 150.

| Metric | k0 | k1 | k2 | k3 | k4 | k5 | k6 | k7 | k8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SHUFF7 full | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 150 | — |
| SHUFF7 query | 15 | 14 | 23 | 39 | 59 | 73 | 98 | 150 | — |
| ARITH2 full | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 150 |

The claimed full-state accuracy curves are exact.

SHUFF7 operations depend on the previous permutation state. Arithmetic uses one register-lifting stage followed by seven ordered reductions.

I also checked that no stored preterminal arithmetic value accidentally matches its target, independently of the explicit `k==8` verification condition.

The raw arithmetic replay contains **629,586** speculative mask decisions, with **zero incompatible-depth batches** in the final artifacts.

These are valid fixed-weight symbolic execution tasks. They do not establish learned language-model reasoning.

### B6.3 Why the forecast-blind scheduler performs so well

The measured four-branch batch ratios are:

- SHUFF7 — **1.173389×** one-branch service.
- ARITH2 — **1.195453×** one-branch service.

A single four-branch service advances four different candidate programs at approximately 17–20% extra cost over a single program.

The nominal uniform blind scheduler begins with a four-branch batch on all 1,000 episodes for each BBH task.

A pure sequence of B4 batches, optionally followed by waiting, accounts for:

- 975/1,000 SHUFF7 blind plans.
- 888/1,000 ARITH2 blind plans.

This makes speculation across all branches unusually inexpensive.

The forecast-blind scheduler can therefore achieve near-saturation without learning the arrival regime:

| Task | Blind completion | Remaining theoretical headroom |
|---|---:|---:|
| SHUFF7 uniform | 97.325% | 2.675 pp |
| SHUFF7 skewed | 97.460% | 2.540 pp |
| ARITH2 uniform | 94.700% | 5.300 pp |
| ARITH2 skewed | 94.685% | 5.315 pp |

For SHUFF7, a 5 pp gain is mathematically impossible at the observed blind baseline, even with perfect completion.

For arithmetic, the threshold is barely attainable against the absolute maximum. The timed clairvoyant comparator reaches only 99.2%, giving approximately 4.5 pp of measured headroom.

This is strong evidence that threshold-shaped reward alone does not produce forecast value when batching makes broad speculative coverage cheap.

### B6.4 Additional fold-boundary caveat

`data.py` selects training examples by base index modulo four, while evaluation candidate actions use offsets of 37, 74 and 111 modulo 150.

For one complete traversal of the 150 base programs, candidate indices differing from the base fold occur for:

| Candidate offset | Candidates outside base evaluation fold |
|---:|---:|
| 0 | 0/150 |
| 37 | 150/150 |
| 74 | 76/150 |
| 111 | 150/150 |

Thus the calibration population is not strictly disjoint from every shifted candidate program evaluated under that base fold.

The full-state curves are identical across programs, so this overlap cannot explain the primary binary completion results. It does weaken the interpretation of the SHUFF7 query-utility result as fully program-disjoint cross-validation.

This is a development-fold issue. No sealed BBH instance was accessed.

**C3-G5 — FAIL.**

---

## B7. Complete deadline sensitivity audit

All 72 rows of `deadline_sweep.csv` were independently reconstructed from paired episode utilities.

Values are aware-minus-blind gains in percentage points.

| Metric | Prior | −5% | −3% | −2% | −1% | 0% | +1% | +2% | +3% | +5% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SLA | Uniform | 6.320 | 5.909 | 5.157 | 4.970 | 3.363 | 2.241 | 2.749 | 2.572 | 0.666 |
| SLA | Skewed | 3.030 | 2.152 | 2.631 | 2.163 | 2.473 | 2.237 | 2.262 | 2.403 | 2.446 |
| Exact | Uniform | 8.675 | 9.000 | 19.300 | 19.300 | 19.300 | 19.300 | 13.950 | 9.175 | 9.750 |
| Exact | Skewed | 6.540 | 6.190 | 12.940 | 12.940 | 12.940 | 12.940 | 9.540 | 9.785 | 9.910 |
| SHUFF7 full | Uniform | 1.375 | −0.750 | −0.200 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| SHUFF7 full | Skewed | 0.395 | 0.000 | −0.140 | −0.030 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Arithmetic | Uniform | −0.675 | −0.200 | −0.025 | −0.050 | 0.050 | 0.000 | 0.000 | 0.000 | 0.000 |
| Arithmetic | Skewed | 0.005 | 0.410 | 0.225 | 0.150 | 0.000 | 0.120 | 0.055 | 0.255 | 0.000 |

At +1%, SLA gains are 2.241 and 2.237 pp. The skewed result also misses 3 pp at −1%.

The separate 4 ms setup perturbation independently reproduces:

| Metric | Uniform | Skewed |
|---|---:|---:|
| SLA | 2.564271 pp | 2.306760 pp |
| Exact completion | 19.300000 pp | 12.940000 pp |

The favorable uniform SLA cells at tighter deadlines cannot replace the prespecified nominal-deadline result.

**C3-G6 — FAIL.**

---

## B8. Forecast fidelity and degradation

### B8.1 Live forecast probe

The measured live predictor consumes an observable serialized queue prefix before speculative dispatch.

| Task | EE | EL | LE | LL | Accuracy | ECE | MI bits |
|---|---:|---:|---:|---:|---:|---:|---:|
| SD | 421 | 58 | 75 | 446 | 0.867 | 0.0182 | 0.4352 |
| SHUFF7 | 433 | 81 | 77 | 409 | 0.842 | 0.0080 | 0.3702 |
| Arithmetic | 424 | 91 | 66 | 419 | 0.843 | 0.0220 | 0.3749 |

The measured median acquisition/forecast costs are approximately 3.242, 4.486 and 4.465 microseconds.

The mechanism is genuinely computed, but the queue-generation process and forecast reliability interventions are synthetic.

The primary policy comparisons use the synthetic regime/forecast draws. They are not an evaluation of naturally observed network forecast reliability.

**C3-G1 — PASS within the registered synthetic-forecast scope.**

### B8.2 Synthetic forecast grid

All 120 degradation rows were independently reconstructed.

I checked the confusion counts, observed accuracy, posterior calibration error, mutual information, purchase fraction and decision value.

The nominal synthetic confusion matrix is `(424, 72, 76, 428)`, giving 85.2% observed forecast accuracy across the common 1,000 draws.

### B8.3 Required robustness cells

| Metric | Prior | q=.75, 30% early | q=.75, 70% early | q=.65, 20% early | q=.65, 80% early |
|---|---|---:|---:|---:|---:|
| SLA | Uniform | 1.590 | **0.000** | 0.000 | 0.000 |
| SLA | Skewed | 0.073 | 0.509 | −0.020 | 0.000 |
| Exact | Uniform | 6.975 | 0.000 | 0.000 | 0.000 |
| Exact | Skewed | 0.000 | 0.000 | 0.000 | 0.000 |
| SHUFF7 full | Uniform | 0.000 | 0.000 | 0.000 | 0.000 |
| SHUFF7 full | Skewed | 0.000 | 0.000 | 0.000 | 0.000 |
| Arithmetic | Uniform | 0.000 | −0.275 | 0.000 | −0.050 |
| Arithmetic | Skewed | 0.000 | 0.120 | −0.030 | 0.000 |

At \(q=.75\), 70% early prevalence, the uniform SLA policy purchases the forecast on zero episodes. Its zero gain is therefore explained by fallback to the blind policy.

The \(q=.65\) maximum-loss tolerance is satisfied in the required cells. The positive-value requirement at \(q=.75\) fails.

**C3-G7 — FAIL.**

---

## B9. Scheduler correctness, causality and timing interpretation

### B9.1 Independent causal checks

The toy dynamic program reproduces its analytical envelope over all 101 probability points, with maximum error \(1.1102230246251565\times10^{-16}\).

I independently reconstructed the registered adversarial test counts from the profiling inputs and the planner's decision logic.

| Check | Result |
|---|---:|
| Toy probability points | 101 |
| Counterfactual pre-arrival replay decisions | 3,521 |
| Live-dispatch prefix pairs | 2,304 |
| Recorded arithmetic masks | 629,586 |
| Unequal-depth arithmetic masks | 0 |
| Reconstructed policy terminal scores | 482,000 |
| Selected SD repair endpoints | 0 |
| Completion-time/miss-mask contradictions | 0 |

The recorded live packet visibility is consistent with the elapsed time at the beginning of each dispatch. The true action is not exposed to the speculative controller before arrival.

I additionally replayed the saved speculative masks against the ordered, normalized service traces and checked all 1,928,000 action-specific completion records. All were consistent with the recorded cost model and a feasible terminal continuation or retained preview. For 1,599 action records, recovering timing required accounting for additional executed steps before selection of a shallower preview.

**C3-G0 — PASS for the specified toy DP and scheduler-causality checks.** This verdict does not clear renderer correctness.

### B9.2 Additional planner-overhead accounting issue

`planner.cpp` charges the measured planner overhead at line 179 for the post-arrival endpoint decision and again at line 190 inside the cost of a continued true-branch step.

Consequently, a post-arrival continuation receives two planner-overhead increments in addition to its underlying profiled service time.

This double increment is present in the reconstructed completion times.

The report describes an extra per-decision charge, but the implemented post-arrival accounting is more conservative than a single planner charge per continued step. It should be stated explicitly, and the distinction matters especially for the sub-millisecond BBH executors.

The recorded values reproduce under the implemented accounting. The impact of changing the accounting on reoptimized decisions remains unmeasured.

### B9.3 Live profiling versus policy replay

The three live workloads are timing probes. The named policies are evaluated through modeled counterfactual service paths fitted from those probes.

The replay transfers each observed step's normalized service residual to alternative batch sizes and extends exhausted paths using the episode median residual.

This preserves considerable temporal information, but it assumes residual transfer across unobserved batch transitions.

The observed live deadline miss rates must not be presented as the measured deadline miss rates of every named policy.

### B9.4 Prospective power

Recalculation of the reported marginal power formulas agrees within floating-point precision.

Both \(\gamma=1\) comparisons have projected power below 80%, approximately 69.2% and 69.9%. Three zero-variance fallback comparisons have unidentified power.

The power calculation also uses large hypothetical alternatives that exceed the available headroom for some BBH contrasts.

Joint confirmation power is unestablished.

---

## B10. Final C3 gate ruling

| Gate | Report | Independent verdict | Reason |
|---|---|---|---|
| C3-G0 | PASS | **PASS, scoped** | Toy DP, causal scheduler logic and terminal replay checks reproduce |
| C3-G1 | PASS | **PASS, scoped** | Measured frozen predictor, with explicitly synthetic forecast environment |
| C3-G2 | PASS | **FAIL under the full SD execution requirement** | Correct episode counts and real GPU timings, but defective DDIM recurrence |
| C3-G3 | FAIL | **FAIL** | Both simultaneous upper bounds exceed 0.5 pp |
| C3-G4 | FAIL | **FAIL** | SLA gains below 5 pp and skewed mixed-policy contrast below 3 pp |
| C3-G5 | FAIL | **FAIL** | Genuine symbolic tasks show essentially no forecast advantage |
| C3-G6 | FAIL | **FAIL** | SLA and BBH do not satisfy the required deadline stability |
| C3-G7 | FAIL | **FAIL** | Multiple zero or negative gains at required q=.75 orientations |
| C3-G8 | FAIL | **FAIL** | Runtime passes, but the corrected frozen end-to-end rehearsal is absent |

### Interpretation of the C3-G2 correction

The narrow timing-count requirement is satisfied. All three tasks have 1,000 live episodes across five separated sessions with real heterogeneous execution.

The fuller experimental instruction additionally requires real SD1.5 denoising sequences. The recurrent latent identity defect violates that requirement.

Accordingly, the timing dataset can be retained as evidence of measured computational workload and hardware service characteristics. It cannot clear the full live SD inference requirement.

**C3 confirmation release — BLOCKED.**

---

# Part C — Release and scientific integrity ruling

## C1. Holdout-seal audit across all seven protected populations

No locked confirmation file, protected speaker recording, confirmation seed evaluation or protected document test split was opened or inspected during this audit.

The following table summarizes the experiment-access evidence.

| Protected population | Unauthorized accesses observed | Status |
|---|---:|---|
| CLINC150-CONFIRM-TEST-V2 | 0 | SEALED |
| FSDD-HOLD-2SPK, including both protected speakers | 0 | SEALED |
| R2-P3 diffusion confirmation seeds 10000–10047 | 0 | SEALED |
| BBH-SHUFF7-CONFIRM100 | 0 | SEALED |
| BBH-ARITH2-CONFIRM100 | 0 | SEALED |
| CORD-V2 test split | 0 | SEALED |
| FUNSD test split | 0 | SEALED |

**Total unauthorized opens observed across the examined evidence: 0.**

This is a scoped audit conclusion. The access hooks cover recorded Python-level events and selected metadata operations. They cannot independently prove the absence of every possible native-library, shell, pre-hook or unrelated process access.

In particular:

- C1's external overlap attestation remains outstanding.
- C3's development lock is retrospective.
- C3's appendable access file is excluded from the immutable result-hash list.
- CORD and FUNSD have no recorded access in these two experiments. Their broader historical access provenance was outside this audit's scope.

No evidence justifies opening any of the seven populations.

---

## C2. Numerical reporting precision

### C2.1 R4-C1

| Recomputed report component | Maximum absolute publication-rounding difference |
|---|---:|
| Core hump, pp | 0.004584 |
| Immediate gain and interval, pp | 0.000484 |
| Core local-risk table | 0.000004925 |
| CSI advantage table | 0.000000497 |
| Pilot reallocation/deduction table | 0.000000476 |
| AWGN risk table | 0.000004762 |
| Speech percentage columns, pp | 0.004573 |
| Speech risk-gain columns | 0.000005000 |
| OOS percentage columns, pp | 0.004987 |
| OOS gain columns | 0.000004761 |

All checked primary table values agree at their printed precision.

**Maximum independent full-precision C1 numerical discrepancy: \(1.116\times10^{-14}\).**

### C2.2 R4-C3

| Recomputed report component | Maximum absolute publication-rounding difference |
|---|---:|
| Live duration quantiles, ms | 0.000491 |
| B1–4 medians, ms | 0.000443 |
| B1–4 ratios | 0.000453 |
| Live misses and transition counts | 0 |
| Primary contrast table, pp | 0.000492 |
| Curvature gains, pp | 0.000391 |
| Deadline grid, pp | 0.000480 |
| Reported forecast degradation gains, pp | 0.000230 |
| GPU runtime, seconds | 0.003967 |

All checked primary table values agree at their printed precision.

**Maximum independent full-precision C3 primary score, timing and grid discrepancy: 0.**

Including the independent toy DP and marginal-power calculations, the maximum is \(1.1103\times10^{-16}\).

The large fresh-versus-archived DINO discrepancy is an experimental implementation mismatch, not a numerical aggregation error.

---

## C3. Mandatory scientific takeaways for the Research Lead

### C3.1 R4-C1

The Round 4 Summary and four-round comparison should carry forward the following conclusions.

1. **The R3 finite verification mechanism remains reproducible.** Its analytical and archived sufficient-statistic results survive independent reconstruction.

2. **The verification hump is conditional on receiver information, cost and task geometry.** The same-task R4 ablation demonstrates a large confidence-information effect at \(c=.35\). The \(c=.22\) diagnostic demonstrates a material interaction with verification price.

3. **Nominal immediate equivalence survives, while the registered risk threshold fails.** Positive risk improvements of 0.00745 and 0.00902 remain scientifically informative, but neither reaches 0.010.

4. **Free exact CSI has a short-block advantage.** Sequential inference erodes the advantage over longer blocks. At the primary length, matched gains are only 0.00119 and 0.00267.

5. **Charged CSI is unsuccessful under the registered accounting.** Pilots lose 22 of 24 reallocation comparisons and all 17 feasible deduction comparisons for the main repetition grid.

6. **Soft coding does not establish a rescue.** The achieved JSCC solutions reduce to complementary codewords. A universal impossibility result for all soft encoders would exceed the evidence.

7. **Lucas is a substantive transfer failure.** The remote classifier predicts even on 95% of held-out utterances. Miscalibration and increased verifier spending together produce the observed loss.

8. **OOS success is conditional on matched priors.** Natural-prior gains have negative simultaneous lower limits. The fixed-policy mismatch test deteriorates materially, and the novelty-SVM convergence warning remains relevant.

9. **Confirmation is underpowered for multiple primary estimands.** The 12 prospective-power failures must be retained.

### C3.2 R4-C3

1. **The published numerical replay is reproducible.** The raw timing and terminal score tables support the reported aggregate values.

2. **The SD renderer contains an established recurrence defect.** The Round 4 Summary must explicitly disclose the coefficient-indexing error and withdraw any implication of a validated live DDIM rehearsal.

3. **The registered finite SLA fails its effect-size threshold.** The valid interpretation is a positive modeled effect of 3.363 / 2.473 pp under the archived utility and measured-service assumptions.

4. **The 19.300 / 12.940 pp exact-completion advantage is exploratory and comparator-sensitive.** It is materially reduced by an independently reconstructed blind schedule. R2's exact-DP objective under R4 median timing also produces a much smaller uniform advantage.

5. **The R2-to-R4 timing comparison is confounded.** B1 latency improves substantially while B4 latency barely changes. Setup, decode, service geometry, runtime implementation, planner class and diffusion correctness differ.

6. **A genuinely sequential threshold task is insufficient for large forecast value.** BBH demonstrates that inexpensive batching can remove most of the theoretical headroom.

7. **No general monotone curvature law is established.** The finite power sweep is nonmonotonic across priors, the low-curvature equivalence gate fails, and the registered SLA, deadline and degradation requirements fail.

8. **The measured predictor operates in a synthetic environment.** No claim of real network forecast reliability or radio acquisition performance is supported.

9. **The GPU budget was respected.** Runtime feasibility alone cannot establish frozen-workflow execution or scientific correctness.

---

## C4. Final release decision

| Release requirement | R4-C1 | R4-C3 |
|---|---|---|
| Numerical reconstruction | PASS | PASS |
| Recorded holdout isolation | PASS | PASS |
| All mandatory scientific gates | **FAIL** | **FAIL** |
| Adequate confirmation power established | **FAIL** | **FAIL** |
| Complete valid frozen workflow | Insufficient for release | **FAIL** |
| Independent authorization available | No | No |
| **Confirmation release** | **BLOCKED** | **BLOCKED** |

### Final determination

**R4-C1 should be retained as a negative hardened development challenge with useful conditional mechanism and resource-boundary evidence. Both C1-A and C1-B fail.**

**R4-C3 should be retained as a negative development challenge with reproducible archived-score scheduling calculations, informative BBH saturation evidence, and a critical SD renderer defect requiring explicit disclosure.**

All seven confirmation populations remain sealed. No holdout release, confirmation execution or retrospective gate relaxation is justified.

**End of independent audit.**