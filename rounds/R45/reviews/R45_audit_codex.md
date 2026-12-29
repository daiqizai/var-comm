# R45-AUDIT — Independent hostile forensic scientific audit

**Binding verdict: `INVALID_BUG_FOUND`**

**R46 ALOI-CONFIRM release decision: `NO-GO — KEEP SEALED`**

| Deliverable | Verdict | Scientific disposition |
|---|---|---|
| R45-C1 | **`INVALID_BUG_FOUND`** | Incorrect implementation of the registered `fixed_beta1` control invalidates the three-path mechanism comparison. Additional protocol and resource violations require resolution. |
| R45-V1 | **`PASS_WITH_AMENDMENTS`** | Central readability contrast reproduces. A failure-count error, methodological limitations and literature mischaracterizations require correction. |
| R46 confirmation lock | **`NO-GO`** | The present Section 4 is insufficiently specified for irreversible confirmation. |

The most serious finding is a **concrete implementation bug**. R45-C1 uses a literal inverse temperature of `1.0` for its fixed-temperature control. R28 requires the **fitted singleton inverse temperature** to be shared across subset sizes. Every one of the 36,000 stored singleton utility comparisons violates the equality that the registered control requires.

The numerical reproduction of the CSV files is otherwise excellent. Reproducing an incorrectly specified experiment does not validate its scientific interpretation.

---

## 1. Audit scope and execution integrity

I conducted this audit using exclusively the specified frozen runtime, Python 3.10.12 and NumPy 2.2.6, with single-thread environment settings, isolated interpreter mode and bytecode generation disabled.

I independently reconstructed the numerical calculations in memory.

- No R45 experiment or supervisor module was imported or executed.
- No GPU inference, training or experimental relaunch occurred.
- No ALOI-CONFIRM image or manifest was opened.
- No repository files were created or modified.
- No Git state was changed.

I inspected the applicable R26, R28, R32, R43 and R44 protocol sources and historical audit decisions. I also verified the relevant pre-R45 Git objects directly using read-only Python.

The audit report is delivered here in Markdown, consistent with the requested read-only, ephemeral execution.

---

# Part I — R45-C1

## 2. P0 — The registered `fixed_beta1` control is implemented incorrectly

### 2.1 Direct source contradiction

The original R28 implementation explicitly defines the fixed-temperature control in [run_r28_c1.py, lines 1345–1359](experiments/R28-C1_aloi_phaseb_dinov2/run_r28_c1.py#L1345-L1359).

```python
b1 = b1_info[0]
betas_fixed = {1: b1, 2: b1, 3: b1}
betas_subset = {1: b1, 2: b2_info[0], 3: b3_info[0]}
```

The inherited R26 implementation independently confirms this definition in [run_r26_c1_p1fix.py, lines 947–968](experiments/R26-C1_dinov2_s3a_p1fix/run_r26_c1_p1fix.py#L947-L968).

R45 instead implements the following in [run_r45_c1.py, lines 406–420](experiments/R45-C1_aloi_calib_qual_twoaxis/run_r45_c1.py#L406-L420).

```python
for cm, b_use in (("fixed_beta1", 1.0), ("subset_beta", beta_k)):
```

The distinction is fundamental.

| Mode | Registered R28 | Actual R45 |
|---|---|---|
| Fixed singleton calibration | \((\hat\beta_1,\hat\beta_1,\hat\beta_1)\) | \((1,1,1)\) |
| Subset recalibration | \((\hat\beta_1,\hat\beta_2,\hat\beta_3)\) | \((\hat\beta_1,\hat\beta_2,\hat\beta_3)\) |

The R28 exception involving a literal outer temperature of one applies to already-calibrated alternative pooling receivers. It does not apply to the four base receivers evaluated here.

### 2.2 Numerical proof from the official artifacts

I verified all 180 entries of `r45_betas.csv` for complete key coverage, finite values and bounds.

The 60 fitted singleton temperatures range from **6.5431765064 to 19.0355197746**. None is remotely close to one.

| Level | Receiver | Fitted singleton beta range |
|---|---|---:|
| L2 | Feature average | 18.837770–19.035520 |
| L2 | Common, wrong, independent pose | 15.659656–15.808721 |
| L3 | Feature average | 11.562814–11.765924 |
| L3 | Common, wrong, independent pose | 9.877590–10.047508 |
| M1 | Feature average | 7.206720–7.443571 |
| M1 | Common, wrong, independent pose | 6.543177–6.751765 |

The three gallery-based receivers have identical fitted singleton temperatures across all 15 level/seed combinations, as expected.

A necessary invariant of R28 is

\[
u_{\mathrm{fixed}\ \hat\beta_1}(S)
=
u_{\mathrm{subset}\ \beta}(S),
\qquad |S|=1.
\]

Independent NPZ reconciliation gives the following result.

| Split | Singleton comparisons | Violations above \(10^{-12}\) | Maximum absolute discrepancy |
|---|---:|---:|---:|
| Cal | 18,000 | **18,000** | 3.8007748865 nat |
| Eval | 18,000 | **18,000** | 3.7817855259 nat |
| Total | 36,000 | **36,000** | 3.8007748865 nat |

For L2 feature averaging, the five-seed eval singleton utility is `0.8041371606` under subset calibration versus `0.0830417923` under the purported fixed control.

This is a massive temperature-scale change.

### 2.3 Binding consequences

The following results lose their claimed R28 scientific interpretation.

- All **90 `fixed_beta1` two-axis rows**.
- All three decomposition rows as registered R28 decompositions.
- The claimed replication of the COIL decomposition interaction \(J=-0.1908\).
- The claim that geometric alignment alone fails to suppress \(\kappa_3\).
- The reported combined `179/180` hit rate as evidence for a fully R28-compatible experiment.
- R46 prediction ④ wherever it inherits this implementation.

The stored decomposition remains meaningful as a separately labeled **unit-temperature versus subset-temperature exploratory contrast**.

The S2 Acc1 selection and the 90 `subset_beta` rows survive this specific bug.

**Recovery limitation.** The NPZ stores aggregated per-object utilities and accuracies. It does not contain the full per-example class logits. Consequently, corrected fixed-temperature utilities cannot be reconstructed exactly from the deliverable NPZ and fitted betas alone. The fixed-temperature scoring must be regenerated from preserved sufficient upstream data or through a separately authorized CALIB-only rerun.

This finding independently determines the overall verdict.

---

## 3. Hash-chain and artifact custody

### 3.1 SHA-256 ledgers — PASS

Independently recomputed every listed file digest and byte count.

| Ledger | Verified | Mismatches |
|---|---:|---:|
| R45-C1 | 12/12 | 0 |
| R45-V1 | 4/4 | 0 |
| Total | **16/16** | **0** |

Selected independently computed artifact identities follow.

| Artifact | SHA-256 |
|---|---|
| C1 ledger | `7b538fbb488cbf4d8414015209a943bddb4fd64ee3e554cfd116a62f8f71e4a0` |
| C1 runner | `1592185305be26cab04cbed4f597544777d6943a6f645448f3cd1814b4037b74` |
| C1 NPZ | `819d322e1e19efef94becc6dd493a8bd921d6aa8e4eb0d21f30942e65a91be0f` |
| C1 two-axis CSV | `d7662b77428c2ac661afa08b82a4e49d802675fee27fdea58dd3d24d80df4378` |
| V1 ledger | `e4e9a8577400e4019ab25c1a9fa890b42e739e70f39c6a5e720b3fdb71e90856` |
| V1 per-image CSV | `dc626023a9ff0c6d324f562e42718e4beaa95283f817e723481f67511902a01e` |
| Literature note | `87f9f14997addeacff4d9d9b60a54960a92b7246c986874077efccdae68f98f9` |

Additional independent checks passed for:

- All **7,200** CALIB PNG byte counts and SHA-256 identities.
- All **64** V1 DEV JPEG SHA-256 identities.
- The CALIB manifest and its deterministic first-100-object rank assignment.
- The DINOv2 checkpoint.
- The cached R32 HF-FP32 CLS array.
- The R25 dataset-selection CSV against its historical ledger.

**Custody limitation.** Neither ledger binds its own creation to an independent immutable timestamp. C1 child stdout/stderr, the runtime preload binary and the literature note are outside the R45 ledgers. The ledgers establish current internal consistency. They cannot independently exclude coordinated replacement of files and ledgers.

### 3.2 Supervisor receipt chain — PASS

I removed each `entry_sha256`, canonically serialized the remaining JSON with sorted keys and compact separators, recomputed its SHA-256 and checked predecessor linkage, sequence, attempt identity and timestamp ordering.

| Sequence | Event | Monotonic time | Verification |
|---:|---|---:|---|
| 1 | `SUPERVISOR_START` | 0.000000 s | PASS |
| 2 | `HOST_PID_BOUND` | 83.817786 s | PASS |
| 3 | `SUPERVISOR_COMPLETE` | 1,121.669855 s | PASS |

Genesis and all subsequent links reconcile exactly.

Final chain head:

```text
896a7d0f1afa3ae076bf3da9fb03d997fc82eaab483f9b342b762028ce1bb7ae
```

The receipt chain contains three events. It does not hash each memory sample or open event into the chain, bind the executing source digests at launch, or preserve the full post-exit device snapshot.

---

## 4. Independent GPU monitoring

### 4.1 Recorded samples

Every line of `external_device_monitor.jsonl` was independently parsed.

| Observation | Recomputed |
|---|---:|
| Total samples | 953 |
| Positive samples | 953 |
| Zero samples | 0 |
| `UNKNOWN` samples | 0 |
| Distinct host PIDs | 1 |
| Host PID | 2720740 |
| Minimum memory | 414 MiB |
| Maximum memory | **5,426 MiB** |
| First timestamp | 83.818 s |
| Last timestamp | 1,120.019 s |
| Mean sampling interval | 1.088446 s |
| Median sampling interval | 1.072 s |
| Maximum sampling interval | **3.176 s** |
| Intervals exceeding 1.5 s | 11 |
| Timestamp reversals or duplicates | 0 |
| Unsampled final interval | 1.650855 s |

The receipt and all 953 monitor observations agree on PID 2720740.

The initial `1,182 → 414 MiB` change is exactly **768 MiB**, providing strong corroboration that the monitored process participated in the intended handshake.

The recorded peak is compatible with the child’s reported `3.731743 GiB` allocated and `4.808594 GiB` reserved, allowing for CUDA context and other device allocations.

### 4.2 Does this resolve R32-C1's P0?

**The specific false-zero PID-monitoring defect is convincingly repaired for the observed model execution. Absolute continuous resource certification remains unsupported.**

R32 had zero positive independent samples. R45 has 953. The evidence is substantially better.

Remaining defects in [supervisor_r45_c1.py](experiments/R45-C1_aloi_calib_qual_twoaxis/supervisor_r45_c1.py):

1. **Startup gap.** No target-process monitoring exists before 83.818 seconds. Source inspection places the model load after acknowledgement, and child stdout reports model loading at 101.12 seconds. The initial imports and CUDA startup remain uncovered.

2. **PID attribution race.** Lines 187–214 accept a unique newly appearing PID above 500 MiB, with a fallback based on memory deltas. There is no independently authenticated container-to-host process mapping. The observed 768 MiB decrement is persuasive corroboration, but the supervisor does not actually require that decrement before accepting its match.

3. **Sampling is periodic.** Sleeping one second after a query produces a mean observed separation of 1.088 seconds and a maximum of 3.176 seconds. Short-lived excursions could escape detection.

4. **Timestamp attribution.** The recorded elapsed time is captured before the handshake delay and device query. It is not an exact timestamp of the observed memory value.

5. **Weak acceptance condition.** Lines 257–270 require only 30 positive samples, permit recorded zeros and impose no maximum monitoring gap. The current artifact happens to have much better coverage than the minimum acceptance rule requires.

6. **Post-exit verification is asserted.** The final receipt records `host_pid_exited_cleanly=true`. The raw post-exit snapshot is absent, so an independent auditor cannot reconstruct that decision completely.

7. **Resource watchdog limitations.** The supervisor enforces a sampled external memory cap. The runner lacks explicit lifetime allocated/reserved limit assertions at bounded work units, and the supervisor does not reserve an independently enforced termination margin.

**Disposition:** Accept `5,426 MiB` as the observed external peak. Withdraw wording claiming independently proven 100% continuous monitoring or an exact one-second cadence.

---

## 5. Open-audit and physical isolation

### 5.1 Exact log reconciliation

| Path/event class | Independent count |
|---|---:|
| Total lines | **14,444** |
| `open64 ALLOWED` | 14,443 |
| `fopen64 ALLOWED` | 1 |
| `ALOI_CONFIRM` | **0** |
| `aloi_confirm_manifest.json` | **0** |
| Any case-insensitive `confirm` | **0** |
| `DENIED` | **0** |
| `BLOCKED` | **0** |
| CALIB PNG opens | **14,400** |
| Distinct CALIB PNG paths | **7,200** |
| Distinct paths overall | 7,228 |

**Every CALIB PNG appears exactly twice, consecutively, in manifest order.** There are zero missing, unexpected, over-read or under-read CALIB paths.

This matches [run_r45_c1.py, lines 156–166](experiments/R45-C1_aloi_calib_qual_twoaxis/run_r45_c1.py#L156-L166), which first hashes `read_bytes()` and then separately calls `Image.open()`.

The remaining 44 entries reconcile exactly.

| Non-PNG category | Entries |
|---|---:|
| Runtime libraries and related metadata | 26 |
| DINO checkpoint/configuration paths | 7 |
| CALIB manifest | 2 |
| Runner, handshake and output artifacts | 9 |
| Total | **44** |

### 5.2 Remaining custody caveats

The mount-isolation implementation is credible for the named paths. The audit evidence supports continued scientific preservation of ALOI-CONFIRM.

The stronger claim of **100% physically proven zero contact with every historical holdout** exceeds the available evidence.

- The inherited [open_audit.c](experiments/R32-C1_dinov2_aloi_preproc_qual/open_audit.c#L34-L59) uses substring-based filtering and selected library interception.
- The R32 cached CLS array was genuinely used and independently hash-verified, yet its path is absent from the open log. This directly demonstrates incomplete path logging.
- The logger records attempted allowed opens before the underlying open result.
- The runner checks the hidden confirmation manifest's existence. That metadata check does not appear as a logged file open.
- The two separate PNG reads create a theoretical verification-to-use gap.
- The supervisor removes previous logs at startup. The superseded run has a retrospective charge record without equivalent independent custody evidence.
- The current preload binary has SHA-256 `d74ccf6940b3d8fac4cd64439ac7e1b5c64286b46494f26ec3adf6697ed200d8`. Neither relevant ledger independently binds that binary.
- V1 has no equivalent external isolation receipt.

**Binding custody finding:** No evidence of unauthorized ALOI-CONFIRM outcome access was found. Absolute physical-seal certification is withheld.

---

# Part II — Independent C1 numerical reconstruction

## 6. S2 single-view operating-point selection — PASS

All 96 NPZ arrays are finite `float64` arrays of shape `(5,100,8)`. The complete expected key space is present.

I verified empty-mask utility, accuracy bounds, singleton symmetry and equality of stored accuracies across both calibration modes.

The registered thresholds are

\[
a_{\rm ref}=\frac{6007}{36000}=0.166861111111\ldots
\]

\[
a_{\rm eligible}\in
\left[\frac{3307}{36000},\frac{8707}{36000}\right].
\]

Independent reconstruction gives:

| Level | Seed 2401 | 2402 | 2403 | 2404 | 2405 | Five-seed mean | Absolute reference gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **L2** | .16569444 | .17041667 | .16500000 | .16250000 | .16583333 | **.16588889** | **.00097222** |
| L3 | .05638889 | .05708333 | .05708333 | .05763889 | .05958333 | .05755556 | .10930556 |
| M1 | .02375000 | .02430556 | .02347222 | .02277778 | .02444444 | .02375000 | .14311111 |

Equivalent five-seed correct counts are 5,972, 2,072 and 855 out of 36,000.

Maximum discrepancy against the recorded seed accuracies is `2.7755575615628914e-17`.

**L2 is uniquely eligible.** It remains uniquely eligible despite the fixed-temperature implementation bug because the singleton argmax is invariant under positive temperature scaling.

The absolute L2–COIL difference is `0.0972222` percentage points.

The R45 report's first M1 seed `0.0237` lies at a floating-point rounding boundary. The exact rate is `171/7200 = 0.02375`. Prefer `0.02375` or consistently rounded `0.0238`.

---

## 7. All 180 two-axis rows independently recomputed

### 7.1 Reconstruction method

I independently constructed the \(H=16\) history distributions using integer dynamic programming over the channel statistics, followed by likelihood-ratio decision integration.

This gives the following exact state counts.

| Statistic | Distinct states |
|---|---:|
| Six marginal and pair statistics | 194,769 |
| \(D=N_1-N_2\) | 33 |
| Full sufficient-statistic pair | 289 |

Both environment distributions normalized exactly in integer arithmetic.

I separately reconstructed:

- Cal-selected receiver masks and view pairs.
- The AAA/AAB action utilities.
- Cal and eval switching roots.
- \(K\), normalized \(\kappa_3\), static, Six, D, Full and Oracle.
- Majority-decoded Rep-5 with error probability `0.05792` at \(\epsilon=0.20\).
- Interleaving break-even points.
- All 10,000 PCG64 seed-4501 object-cluster bootstrap draws.
- All 1,080 reported CI endpoints.

The resampling unit was the physical object. All seeds and within-object views remain coupled, with fitted policies held fixed.

### 7.2 Maximum absolute discrepancies

These are the observed maxima from the independent calculation, including alternative floating-point reduction orders.

| Quantity | Maximum absolute discrepancy |
|---|---:|
| `u1_nat`, `u3_nat` | 0 |
| `K_raw_cal` | 1.1102230246251565e-16 |
| `K_raw_eval` | 1.1102230246251565e-16 |
| `kappa3_eval` | 2.220446049250313e-16 |
| `w_lo_cal` | 2.7755575615628914e-17 |
| `w_hi_cal` | 5.551115123125783e-17 |
| `w_lo_eval` | 5.551115123125783e-17 |
| `w_hi_eval` | 8.326672684688674e-17 |
| `U_static_nat` | 2.220446049250313e-16 |
| `Six_minus_Static_nat` | 2.601001011792725e-16 |
| `D_minus_Static_nat` | 1.5590827240341554e-16 |
| D CI lower | 4.597017211338539e-17 |
| D CI upper | 8.847089727481716e-17 |
| `Full_minus_Static_nat` | 1.2836953722228372e-16 |
| Full CI lower | 6.071532165918825e-17 |
| Full CI upper | 9.454242944073599e-17 |
| `Full_minus_Six_nat` | 1.6371452804531117e-16 |
| Full−Six CI lower | 1.9741352000349497e-16 |
| Full−Six CI upper | 1.2598429244281562e-16 |
| `D_rep5_eps20_nat` | 9.746977530644685e-17 |
| `Oracle_minus_Static_nat` | 9.8879238130678e-17 |
| `D_over_Full` | 4.407252340854484e-12 |
| Interior `interleave_rho_star` | 3.552713678800501e-15 |

All 180 row keys, mask selections, pair selections and interval classifications agree.

The ratio discrepancy arises from division by very small gains, with the minimum positive Full gain only `2.8457423e-7` nat. A separate independently written multinomial reconstruction matching the original numerical reduction convention reproduced **all 104 nonempty D/Full ratios and all 124 numerical rho entries exactly**, including the questionable endpoint behavior.

Identity checks across the grid also passed.

\[
\max|K(f)-K(u)|=1.1102230246251565\times10^{-16}
\]

\[
\max|\Delta_H-\Delta_L-K/16|
=2.0816681711721685\times10^{-17}.
\]

**Numerical arithmetic verdict: PASS.**

**Registered scientific interpretation: INVALID for the fixed-temperature rows.**

---

## 8. Interval-hit claims and hidden edge behavior

### 8.1 The recorded 179/180 count is arithmetically correct

| Cal prediction | Eval outcome | Rows |
|---|---|---:|
| Inside | Inside | 104 |
| Outside | Outside | 75 |
| Outside | Inside | 1 |
| Inside | Outside | 0 |

The sole mismatch is precisely the reported M1, subset-beta, common-pose, `101`, \(w=0.23\) configuration.

- Cal upper root `0.2289450285`.
- Eval upper root `0.2341502304`.
- Oracle gain `0.0000762129708643` nat.
- Frozen Full gain zero.

Important qualifications:

1. The valid subset-beta portion gives **89/90**, or **98.8889%**.
2. The unit-temperature control contributes 90/90.
3. The 180 rows contain only 160 distinct configurations after eliminating exact duplicated pair-mode rows.
4. The 90 subset-beta rows contain only **70** distinct configurations after that elimination.
5. Every row reuses the same 100 objects.

The reported `99.44%` is a descriptive grid agreement rate. It cannot be treated as 180 independent prospective successes.

### 8.2 `interleave_rho_star` — confirmed endpoint bug

[Lines 581–588](experiments/R45-C1_aloi_calib_qual_twoaxis/run_r45_c1.py#L581-L588) require a strict interior crossing.

```python
if u0 > u_fl > u1c:
```

Exactly 76 configurations have `Full == Static`.

| Recorded endpoint behavior | Count |
|---|---:|
| Blank | **56** |
| Numerical value approximately 1 | **20** |
| Total tied rows | **76** |

The largest deviation of a numerical tied endpoint from one is `1.4432899320127035e-15`.

Changing mathematically equivalent floating-point reduction order changes which tied endpoints become blank.

The report prints `(1.0)` for the two examples at C1 report lines 39–40. Both corresponding CSV fields are actually empty.

The intended mixing model includes \(\rho=1\). In these tied configurations, the endpoint is a valid break-even boundary. The export should deterministically distinguish:

- Interior root.
- Endpoint tie at one.
- No crossing.
- Degenerate or nonunique crossing.

A numerical tolerance must be applied consistently.

### 8.3 D/Full ratio is not universally bounded by one

The M1 subset-beta common-pose `110`, \(w=0.15\) row records

\[
D/\mathrm{Full}=1.0042682355.
\]

This can occur because the policies are frozen using calibration utilities and evaluated on different views. Full has the larger information set, but its cal-selected policy need not dominate every eval realization.

Calling D/Full a universal information-retention percentage would therefore be incorrect. It is a descriptive ratio of observed gains.

---

## 9. Strong receiver audit

### 9.1 Does the cal-selected L2 route lose on eval?

For L2 subset-beta, the selected route is genuinely `FFCFFCC`.

| Mask | Selected | Cal CP−FA | Eval CP−FA |
|---|---|---:|---:|
| 001 | FA | −.096169 | −.096920 |
| 010 | FA | −.096169 | −.096920 |
| 011 | CP | +.009176 | +.008432 |
| 100 | FA | −.096169 | −.096920 |
| 101 | FA | −.017498 | −.019567 |
| 110 | CP | +.009176 | +.008432 |
| 111 | CP | +.032834 | +.032508 |

**No aggregate mask loses to the alternative pure receiver on eval.** The same statement holds separately for each L2 seed.

This is a legitimate positive result.

However, the route is population-selected. At the individual-object level, the selected receiver loses to the alternative on respectively **32, 32, 52, 32, 48, 52 and 37 objects** across the seven masks.

The receiver is not an object-specific oracle and must never be presented as one.

### 9.2 Recomputed headline configuration

For L2 subset-beta, `FFCFFCC`, pair `110`, \(w=0.20\):

| Quantity | Independent reconstruction |
|---|---:|
| Cal switching interval | [.143521975, .249120372] |
| Eval switching interval | [.144683115, .249810727] |
| \(K_{\rm cal}\) | .673266001 |
| \(K_{\rm eval}\) | .676296158 |
| \(\kappa_3\) | .841020899 |
| Static utility | .618553767 |
| Six−Static | +.005426320 |
| D−Static | +.007879971 |
| D 95% CI | [.003152761, .012532092] |
| Full−Static | **+.008064862** |
| Full 95% CI | **[.003131415, .012923894]** |
| Full−Six | **+.002638542** |
| Full−Six 95% CI | **[.001746649, .003525423]** |
| D+Rep5−Static | +.006903042 |
| Oracle−Static | +.010013664 |
| D/Full | 97.70745% |
| Rep5/Full | 85.59405% |
| \(\rho^*\) | .934438032 |

The headline numerical cells reproduce.

A supplementary paired bootstrap of the linear retention margin gives

\[
\Delta_D-0.95\Delta_{\rm Full}
\]

with a 95% interval of approximately **[0.00014986, 0.00028717] nat**.

This is a more stable inferential quantity than dividing bootstrap gains. Five of the 10,000 Full bootstrap replicates are nonpositive.

### 9.3 The omitted `101` comparison materially changes the conclusion

The committed [R44 advisor report, lines 51–54](rounds/R44/summary/ADVISOR_REPORT_R41_R44_zh.md#L51-L54) explicitly proposes a `strong_rx (101)` internal test.

R45's L2 strong receiver selects `110` under both available pair modes. Therefore, the advertised two-axis CSV contains **no L2 subset-beta strong-receiver `101` row**.

I independently reconstructed the missing planned comparison from the NPZ, keeping the same calibrated receiver route and \(w=0.20\).

| Strong receiver configuration | Full−Static | 95% CI | Full−Six | 95% CI |
|---|---:|---|---:|---|
| Reported `110` | +.00806486 | **[+.00313141, +.01292389]** | +.00263854 | [+.00174665, +.00352542] |
| Previously proposed `101` | +.00811534 | **[−.00115328, +.01743564]** | +.00264108 | [+.00168459, +.00360521] |

The two point estimates are similar. Their uncertainty differs materially.

**The previously proposed pair fails the strict positive Full−Static confidence-bound criterion on CALIB.**

There is a defensible calibration reason for choosing `110`: its cal pair utility exceeds `101` by `0.005665857` nat. I found no direct evidence that the implementation selects the pair using eval utility.

Nevertheless, the deviation from `101` must be disclosed, and the planned comparison must be published alongside the selected pair. Otherwise, the report conceals a consequential sensitivity.

---

## 10. Three-path decomposition

I independently recomputed all 42 numerical decomposition cells using aggregated NPZ utilities and an independent inclusion–exclusion calculation.

| Level | \(k_{I0}\) | \(k_{W0}\) | \(k_{C0}\) | \(k_{I1}\) | \(k_{W1}\) | \(k_{C1}\) |
|---|---:|---:|---:|---:|---:|---:|
| L2 | .997213 | 1.032350 | 1.025984 | .855627 | .774908 | .572811 |
| L3 | .995395 | 1.034351 | 1.040336 | .887555 | .821042 | .624661 |
| M1 | .992955 | 1.034539 | 1.053716 | .904865 | .868632 | .733407 |

| Level | \(T\) | \(R\) | \(A\) | \(B\) | \(B'\) | \(R'\) | \(A'\) | \(J\) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L2 | .424402 | −.035137 | +.006367 | .453173 | .141586 | .080719 | .202097 | −.311587 |
| L3 | .370734 | −.038956 | −.005985 | .415675 | .107840 | .066513 | .196382 | −.307836 |
| M1 | .259548 | −.041584 | −.019177 | .320309 | .088090 | .036233 | .135225 | −.232220 |

Maximum absolute discrepancies against the CSV and JSON:

| Level | Maximum discrepancy |
|---|---:|
| L2 | 4.107825191113079e-15 |
| L3 | 2.6645352591003757e-15 |
| M1 | 4.440892098500626e-15 |

Both telescoping paths and \(J=B'-B\) reconcile exactly under my reduction order.

**All arithmetic passes. The registered mechanism claim fails.**

The decomposition mixes unit-temperature and independently fitted subset-temperature conditions. It confounds the effect of fitting singleton calibration with the effect of changing temperature by subset size.

Moreover, even if these were valid registered controls, the displayed ordered \(R\) is negative in all three levels. R28 Gate B requires a strictly positive lower confidence bound for \(R\). The current report's mechanism-replication language would still be inappropriate.

---

## 11. R28 protocol parity and preprocessing

### 11.1 Static parity matrix

| Component | Finding |
|---|---|
| Gallery/cal/eval `0::3`, `1::3`, `2::3` | PASS |
| 24/24/24 disjoint viewpoint assignment | PASS |
| Five seeds 2401–2405 | PASS |
| Three independent optical realizations | PASS |
| `SPACING_60=((0,1,2),(0,4,8))` | PASS |
| Wrong-pose shifts `(0,12,6)` | PASS |
| L2 `(1.4,32,.15,2)` | PASS |
| L3 `(1.7,40,.20,3)` | PASS |
| M1 `(2.0,48,.25,0)` | PASS |
| Optical random-generator separation | PASS |
| Reflected Gaussian blur, cutout and noise | PASS |
| Black padding and PIL bicubic initial resize | PASS |
| Information gain `log(100)+log p` | PASS |
| Bounded cal-only beta optimization | Structurally consistent |
| Subset-specific beta application | PASS |
| Fixed singleton-beta application | **FAIL** |
| Original R28 inference precision | Changed intentionally |
| Full R28 factorial and control matrix | NOT_RUN |
| Original R28 bootstrap and scientific gates | NOT_RUN |

R45 also omits some R28 beta-fit diagnostics, including exported stationarity residuals and NLL objectives. The available artifacts do not permit an independent refit of the temperature parameters.

### 11.2 Preprocessing qualification

The clean gallery uses the verified R32 HF-FP32 feature cache. The degraded inputs use the GPU tensor processing implementation at [lines 183–192](experiments/R45-C1_aloi_calib_qual_twoaxis/run_r45_c1.py#L183-L192).

| Comparison | Reported minimum cosine | Finding |
|---|---:|---|
| Clean cached gallery vs live HF | .999999936 | Excellent recorded agreement |
| L2 degraded GPU vs HF-PIL | .999112248 | Above .995 |
| L3 degraded GPU vs HF-PIL | .999428511 | Above .995 |
| M1 degraded GPU vs HF-PIL | .998968780 | Above .995 |

The reported values agree with the JSON and child stdout. I did not independently rerun the model.

The remaining scientific caveats are material.

1. **The degraded production path is Torch bicubic FP32.** The report's description of fully canonical HF-FP32 preprocessing is too broad.

2. The HF comparison rounds degraded pixels to uint8, while the GPU production branch retains continuous FP32 inputs.

3. The 64-image comparison contains 16 objects at four views. It does not establish equivalence across all objects, seeds or optical realizations.

4. R32's registered M1 test used seed 240102 and a particular batch sequence. R45 uses `240100 + seed_slot`, which gives 240100 for M1, and a different comparison batch arrangement.

5. R45 does not preserve the R32 dual degraded-reference comparison against both HF float-origin and rounded-PIL inputs.

6. Lines 245–246 record `pass_0995` without enforcing an abort on failure. The supervisor's success verdict does not require the preprocessing parity threshold.

7. Feature cosine agreement alone does not establish matching class margins, calibrated logits or switching decisions.

8. The R26 COIL reference used BF16 autocast. Cross-dataset similarities can therefore include a numerical-precision contribution.

9. The report's 216,000 count correctly describes the primary degraded image forwards. Including the explicit clean and degraded parity comparisons gives 216,448 image-level forward evaluations in the visible R45 runner.

**Disposition:** The FP32 change is scientifically reasonable and removes the specific BF16 production exposure. Accept the recorded parity as promising engineering evidence. Withhold unrestricted canonical-preprocessing equivalence certification.

---

## 12. Prospective status and data separation

### 12.1 What was genuinely pre-established?

I verified Git commit `6c7ce49d8761e76ada2a38612c02ba55d0f9e874` and its R44 successor `8939ae0bbcb1186c5465b4ee05ed636438b4f622`.

The committed [R43 report, Section 4](experiments/R43-C1_dinov2_strong_rx_k_theory/REPORT.md#L189-L194) establishes the COIL-informed ladder

\[
w\in\{0.15,0.20,0.25\}
\]

and identifies \(w=0.20\) as the primary modeling reference.

Consequently:

- The weight `0.20` has genuine pre-R45 documentary support.
- The designation is explicitly COIL-informed.
- The L2 operating-point rule was established before the R45 results.
- The exact ALOI route `FFCFFCC` and pair `110` were determined during R45.
- The particular joint headline configuration cannot be represented as independently preregistered before R45.

The R45 implementation uses cal utilities for routing and pair selection. I found no direct use of eval utility to make those programmatic selections.

However, the exact configuration can become prospective **for a future untouched CONFIRM evaluation** only after the corrected protocol is independently frozen.

### 12.2 The R44 object-split commitment was abandoned

The pre-run [R44 advisor report](rounds/R44/summary/ADVISOR_REPORT_R41_R44_zh.md#L51-L54) specifies **50 calibration objects and 50 internal validation objects**.

R45 uses every one of the 100 CALIB objects in both cal and eval, separated by viewpoints.

The current description at [C1 report line 14](experiments/R45-C1_aloi_calib_qual_twoaxis/REPORT.md#L14) correctly describes the viewpoint assignment. It fails to disclose the change from the earlier object-disjoint validation plan.

This matters because the gallery, class identities, object-specific appearance distributions and scene characteristics remain shared.

As a supplementary sensitivity analysis, I split the NPZ by the first and second 50 ranked objects and recomputed receiver choice in each direction.

| Calibration objects | Selected mask |
|---|---|
| First 50 | `FFFFFFC` |
| Second 50 | `FFCFCCC` |
| All 100 | `FFCFFCC` |

The receiver route is sensitive to object composition.

These exploratory calculations retained the original all-object beta fits and gallery, so they cannot retroactively establish a clean independent 50/50 validation.

**Required report wording:** “Within-ALOI-CALIB, same-object, view-disjoint calibration/evaluation with frozen policies.”

Object-disjoint external confirmation remains **NOT_RUN**.

---

## 13. C1 report transcription and overclaim audit

I checked the numerical cells in the S2 table, all nine displayed headline rows, the three decomposition rows, and their numerical narrative claims against the source artifacts and reconstructed results.

The displayed numerical tables generally reproduce to their stated precision. Exceptions and interpretation failures follow.

| Location in C1 `REPORT.md` | Finding |
|---|---|
| Line 4 | Absolute physical zero-contact certification exceeds the audit evidence. |
| Line 6 | Recorded counts and peak agree. Continuous one-second monitoring is overstated. |
| Line 7 | Recorded parity agrees. The production pipeline is hybrid HF-gallery/Torch-degraded FP32. |
| Line 8 | Official and superseded times agree. The apparent budget breach is omitted. |
| Lines 20–22 | S2 values agree, subject to the M1 rounding tie. |
| Line 30 | `179/180` agrees arithmetically. Ninety rows use the wrong registered control. |
| Lines 36–44 | Numerical values, confidence intervals and reported retention fractions reconcile. |
| Lines 39–40 | `(1.0)` rho entries silently replace empty CSV fields. |
| Line 47 | The COIL `+0.664` reference and the 38.7% K reduction reconcile. The interval comparison also changes the view pair. |
| Line 48 | Calling `0.226` the original R28 FA boundary is misleading. That endpoint is for `101`. The original `110` endpoint is `0.228571239`. Both give zero gain at `.23`. |
| Line 49 | 97.7%, 85.6% and `.9344` reconcile. Rep-5 transmits a repeated D-derived action bit. |
| Line 50 | The claim that only L3 FA `.16` has a strictly positive CI is false. |
| Lines 58–60 | All decomposition cell arithmetic agrees. Registered fixed-beta semantics fail. |
| Line 62 | Cross-dataset mechanism replication and the causal interpretation of recalibration are unsupported. |
| Lines 68–72 | The future lock remains incomplete and cannot authorize release. |

### Specific correction to the deep-degradation claim

Within the valid subset-beta controls alone, strictly positive Full−Static lower bounds exist for:

- L3 FA `110` at `.15`, `.16`, `.20`.
- L3 FA `101` at `.15`, `.16`, `.20`.
- M1 FA `110` at `.15`, `.16`.
- M1 FA `101` at `.15`.

For example, M1 FA `101`, `.15` gives

\[
+0.00081115\ [0.00001378,\ 0.00159087].
\]

The strong subset-beta rows at L3/M1 have 14 intervals straddling zero and six degenerate zero intervals. None has a strictly positive lower bound.

The report should distinguish those two cases. At 100 classes, random guessing is 1%. Calling L3's 5.76% “almost random” also requires qualification.

---

# Part III — R45-V1

## 14. Data lineage and reconstruction integrity

The per-image file contains exactly 256 complete rows representing 64 distinct DEV photographs and four reconstruction arms.

Independent checks verified:

- 64/64 image IDs match R25-P1 DEV.
- All 64 image file identities match the recorded historic hashes.
- Zero filename overlap with the 128 reserved COCO filenames in the R20 manifest.
- Exactly four arms per image.
- Target labels match `unt_cat` and the recorded MCQ answer.
- Every selected distractor matches the first non-target option.
- All stored YN-positive, YN-negative, YN-pair and ranking indicators agree with the recorded probabilities and defined tie rules.
- All 32 aggregate means in `r45_v1_summary.json` agree exactly.
- All reported clean-reference transitions agree exactly.

The R45-V1 source header mentions `FIT+DEV=80`, while execution actually uses 64 DEV rows. Correct the stale header.

### Bootstrap reproducibility

The report's intervals reproduce when the image IDs are sorted before applying the shared 10,000-draw `PCG64(4502)` matrix.

That exact ordering is independently corroborated by [plot_r45_figure.py, lines 298–305](rounds/R45/summary/plot_r45_figure.py#L298-L305).

The V1 runner itself does not generate the bootstrap or McNemar results. Replaying in CSV insertion order yields some different interval endpoints. The ordering and statistical analysis must be explicitly registered and ledger-bound.

---

## 15. Independent V1 means and confidence intervals

The following tables give all stored numerical outcome means, including additional probability and ranking outcomes omitted from the report.

### 15.1 Perceptual and categorical outcomes

| Arm | LPIPS [95% CI] | DINO [95% CI] | MCQ % [95% CI] |
|---|---|---|---|
| Clean | 0 [0, 0] | 1 [1, 1] | 98.4375 [95.3125, 100] |
| Full VQ | .107346 [.100891, .114132] | .882362 [.866020, .897365] | 100 [100, 100] |
| S6 + AR | .360057 [.346976, .373190] | .494271 [.456126, .532854] | 92.1875 [84.375, 98.4375] |
| S5 + AR | .427193 [.413883, .440563] | .368154 [.326774, .411415] | 82.8125 [73.4375, 92.1875] |

### 15.2 Binary readability outcomes

All entries are percentages.

| Arm | YN positive [95% CI] | YN negative [95% CI] | YN pair [95% CI] | Pairwise ranking [95% CI] |
|---|---|---|---|---|
| Clean | 89.0625 [81.25, 95.3125] | 100 [100, 100] | **89.0625 [81.25, 95.3125]** | 100 [100, 100] |
| Full VQ | 89.0625 [81.25, 96.875] | 98.4375 [95.3125, 100] | **87.5 [79.6875, 95.3125]** | 98.4375 [95.3125, 100] |
| S6 + AR | 71.875 [60.9375, 82.8125] | 95.3125 [89.0625, 100] | **70.3125 [57.8125, 81.25]** | 95.3125 [89.0625, 100] |
| S5 + AR | 62.5 [51.5625, 73.4375] | 95.3125 [89.0625, 100] | **59.375 [46.875, 71.875]** | 85.9375 [76.5625, 93.75] |

`yn_auc_ok` is a per-image target-versus-distractor ranking indicator. Its average should not be labeled an ordinary pooled ROC AUC without further definition.

### 15.3 Probability and log-probability outcomes

| Arm | MCQ target log-probability | Target Yes probability | Distractor Yes probability |
|---|---|---|---|
| Clean | −.112200 [−.158960, −.074135] | .762279 [.713842, .806904] | .079859 [.061894, .100891] |
| Full VQ | −.134372 [−.180241, −.093165] | .746142 [.691286, .795110] | .096094 [.074592, .122126] |
| S6 + AR | −.306340 [−.436868, −.198576] | .639617 [.574382, .701354] | .150041 [.119349, .184534] |
| S5 + AR | −.449422 [−.612951, −.302926] | .566451 [.493423, .637953] | .151456 [.119496, .188272] |

---

## 16. Paired contrasts, win/loss counts and exact McNemar tests

For each binary contrast, I independently evaluated

\[
p=\min\left(1,\;
2\sum_{j=0}^{\min(W,L)}
\binom{W+L}{j}2^{-(W+L)}\right).
\]

I recomputed all six arm pairings across all ten numerical outcomes, including all 30 binary transition/McNemar comparisons.

### 16.1 Complete YN-pair and MCQ contrasts

Differences and confidence intervals are in percentage points.

| Contrast | Metric | Mean [95% CI] | W/L | Exact two-sided \(p\) |
|---|---|---|---:|---:|
| VQ−Clean | YN pair | −1.5625 [−9.375, 6.25] | 3/4 | 1 |
| VQ−Clean | MCQ | +1.5625 [0, 4.6875] | 1/0 | 1 |
| S6−Clean | YN pair | **−18.75 [−29.6875, −7.8125]** | 2/14 | **.0041809082** |
| S6−Clean | MCQ | −6.25 [−12.5, −1.5625] | 0/4 | .125 |
| S6−VQ | YN pair | **−17.1875 [−28.125, −7.8125]** | 1/12 | **.0034179688** |
| S6−VQ | MCQ | −7.8125 [−15.625, −1.5625] | 0/5 | .0625 |
| S6−S5 | YN pair | +10.9375 [0, 21.875] | 10/3 | .0922851563 |
| S6−S5 | MCQ | +9.375 [1.5625, 17.1875] | 7/1 | .0703125 |
| S5−Clean | YN pair | −29.6875 [−42.1875, −17.1875] | 1/20 | .0000209808 |
| S5−Clean | MCQ | −15.625 [−25, −7.8125] | 0/10 | .001953125 |
| S5−VQ | YN pair | −28.125 [−40.625, −17.1875] | 1/19 | .0000400543 |
| S5−VQ | MCQ | −17.1875 [−26.5625, −7.8125] | 0/11 | .0009765625 |

### 16.2 Remaining binary transitions

Each entry gives W/L followed by the exact two-sided p-value.

| Contrast | YN positive | YN negative | Pairwise ranking |
|---|---|---|---|
| VQ−Clean | 3/3, 1 | 0/1, 1 | 0/1, 1 |
| S6−Clean | 2/13, .00738525 | 0/3, .25 | 0/3, .25 |
| S6−VQ | 0/11, .00097656 | 1/3, .625 | 1/3, .625 |
| S6−S5 | 8/2, .109375 | 2/2, 1 | 8/2, .109375 |
| S5−Clean | 1/18, .00007629 | 0/3, .25 | 0/9, .00390625 |
| S5−VQ | 1/18, .00007629 | 0/2, .5 | 1/9, .02148438 |

### 16.3 Complete perceptual contrasts

| Contrast | LPIPS difference [95% CI] | DINO difference [95% CI] |
|---|---|---|
| VQ−Clean | +.107346 [.100891, .114132] | −.117638 [−.133980, −.102635] |
| S6−Clean | +.360057 [.346976, .373190] | −.505729 [−.543874, −.467146] |
| S6−VQ | +.252711 [.243045, .262492] | −.388091 [−.423475, −.353612] |
| S6−S5 | **−.067136 [−.073335, −.061031]** | **+.126117 [.090689, .162454]** |
| S5−Clean | +.427193 [.413883, .440563] | −.631846 [−.673226, −.588585] |
| S5−VQ | +.319847 [.309531, .330193] | −.514208 [−.553748, −.474910] |

All numerical cells in V1 report tables 1 and 2 reconcile within displayed rounding precision when using the sorted-ID bootstrap convention.

The positive MCQ percentile interval for S6−S5 and its McNemar \(p=.0703125\) are compatible. These procedures have different finite-sample behavior. A positive percentile lower bound here must not be used to claim that the exact binary test passed.

---

## 17. Confirmed V1 reporting error — 10/14, not 11/14

[V1 report line 36](experiments/R45-V1_var_readability_probe/REPORT.md#L36) states that 11 of 14 Clean-to-S6 YN-pair failures were still correctly classified by MCQ.

Independent reconstruction gives:

| Observation | Count |
|---|---:|
| Clean YN pair correct → S6 incorrect | 14 |
| Of those, S6 MCQ correct | **10** |
| Of those, S6 MCQ incorrect | **4** |
| Correct masking fraction | **71.4286%** |
| Reported masking fraction | 78.6% |

The four MCQ failures are:

- `533206` — wine glass.
- `180487` — dining table.
- `210032` — person.
- `179642` — chair.

All five cited probability examples reproduce to the displayed precision.

| Image | Verified observation |
|---|---|
| 455937 | TV Yes probability .914901 → .320821 |
| 222825 | Oven Yes probability .914901 → .320821 |
| 179642 | Umbrella Yes probability .182426 → .705785 |
| 210032 | Cake Yes probability .037327 → .592667 |
| 363207 | Cup Yes probability .182426 → .562177 |

The count of three distractor-positive failures is correct.

The `11/14` error also appears in:

- [R45 literature note, line 21](rounds/R45/literature/R45_lit_var_soft_rx.md#L21).
- [R45 figure generator, line 326](rounds/R45/summary/plot_r45_figure.py#L326).

All three locations and the rendered figure require correction.

The central conclusion survives. MCQ accepts the generated image in a majority of paired readability failures.

---

## 18. V1 static rollout and methodological audit

### 18.1 VAR rollout — no material implementation bug found

I compared [run_r45_v1.py, lines 167–228](experiments/R45-V1_var_readability_probe/run_r45_v1.py#L167-L228) with the R25 engine and the actual frozen upstream VAR source.

The following checks passed.

- Correct ten-scale grid sequence.
- Correct handling of 1-based keep counts and zero-based scale indices.
- Ground-truth tokens used only for the retained prefix.
- Null class 1000.
- Correct positional-level offsets.
- Greedy continuation at subsequent scales.
- Correct convolutional residual after bicubic upsampling.
- Correct area-downsampling for the next-scale input.
- Correct KV-cache lifecycle, including cleanup.
- Correct final VAE decoding.

R25 invokes `shared_ada_lin(cond_BD)` explicitly. R45 passes `cond_BD` directly. The frozen model is constructed with `shared_aln=False`, for which upstream `shared_ada_lin` is `nn.Identity()`. This difference is benign.

I found no path feeding ground-truth fine-scale tokens into the generated continuation.

### 18.2 R25 preprocessing differs materially

The R25 implementation at [lines 756–771](experiments/R25-P1_var_causal_spillover/run_r25_p1.py#L756-L771) performs:

1. Bicubic antialiased resize using the shorter side.
2. Center crop to 256×256.

R45 [lines 58–63](experiments/R45-V1_var_readability_probe/run_r45_v1.py#L58-L63) performs:

1. Integer center square crop.
2. PIL `resample=2`, corresponding to bilinear resize.

This changes sampling, interpolation and potentially retained object boundaries.

The R25 Qwen task also uses an untouched-object crop and a different prompt. R45 asks about the full 256×256 image with a “clearly present” prompt.

The four R45 arms remain internally paired under the same source preprocessing. The R45 result is a new readability diagnostic. Claims of exact R25 measurement comparability must be withdrawn.

### 18.3 Single-distractor selection

The selected distractor is deterministically the first non-target option.

The original R25 candidates were generated using deterministic hash ordering over non-annotated categories, so there is no evidence of choosing the easiest distractor after model evaluation.

Nevertheless:

- Only one negative category is tested.
- The target distribution is concentrated, including 19 person images and eight chair images.
- No negative category matching by frequency or semantic similarity is performed.
- Original-image annotation absence does not establish absence in a generated image.
- Annotation absence is an imperfect proxy for exhaustive visual absence.

Calling this a comprehensive hallucination detector is unjustified.

### 18.4 Qwen BF16 and prompt artifacts

The reader uses BF16 model inference followed by FP32 probability computation over restricted answer-token sets.

I independently verified that `A`, `B`, `C`, `D`, `Yes` and `No` are present as individual vocabulary entries in the frozen tokenizer.

The observed Yes probabilities are strongly quantized. Their implied two-logit differences closely follow increments of \(1/8\).

Three positive-answer cases are exactly tied at \(P(\mathrm{Yes})=0.5\):

| Image | Arm |
|---|---|
| 426329 | Clean |
| 356248 | Full VQ |
| 325838 | S6 + AR |

Changing the positive rule from `>=.5` to `>.5` gives:

- Clean 56/64.
- Full VQ 55/64.
- S6 44/64.
- S5 38/64.

The S6−Clean paired result remains 2/14 with \(p=.0041809\). The S6−S5 comparison changes from 10/3 with \(p=.0923\) to 9/3 with \(p=.1460\).

The central degradation finding is robust to this simple threshold sensitivity. The incremental scale-6 claim is weaker.

Further issues:

- “Is a oven” and similar grammatical constructions create category-dependent prompts.
- The probabilities are conditional on two answer logits, with no external probability calibration.
- MCQ and YN pair measure different prompt and decision tasks.
- DINO/Qwen receive truncated uint8 reconstructions, while LPIPS receives the continuous reconstruction tensors.
- The same frozen evaluator is used for all outcomes, without independent human verification of disappearance or hallucination.

The supportable conclusion is that **this frozen reader under these prompts exhibits materially reduced readability**.

### 18.5 Overclaim and power corrections

The following V1 claims require amendment.

**“VQ does not destroy semantics.”** A McNemar p-value of one establishes no detectable directional difference. The paired interval permits a loss of 9.375 percentage points. Equivalence has not been demonstrated.

**“Lossless quantization upper bound.”** Full VQ is a lossy codec reconstruction, visibly confirmed by LPIPS `.107346`.

**“Intrinsic semantic collapse.”** The tested procedure is null-class, greedy VAR-d16 continuation with one specified reader. Other continuation and evaluation procedures were not investigated.

**“N≥128 guarantees sufficient power.”** Unsupported. Under a prospective plug-in model using the observed S6−S5 discordance probabilities, the estimated two-sided exact McNemar power at \(N=128\) is approximately:

| Outcome | Estimated power |
|---|---:|
| YN pair | 74.96% |
| MCQ | 85.27% |

These are illustrative estimates under assumed true effect rates. The observed developmental effect is itself uncertain.

**“Category and attribute readability.”** Only category and binary presence are evaluated. Fine-grained attribute and count readability remain `NOT_RUN`.

**“432-bit soft channel coding.”** The source arithmetic is correct: 55 prefix tokens require 660 bits, scale 6 requires 432 bits, and their combined source payload is 1,092 bits. A 432-channel-use code with genuine error-correction redundancy cannot also carry 432 unrestricted information bits under the same binary-use budget. The future protocol must explicitly specify payload reduction, coding rate and all additional mapping information.

---

## 19. Literature-note audit

I inspected all three saved search-result JSON files, the three cached arXiv HTML documents and the two remaining abstract records using the frozen runtime.

All five cited titles, identifiers and publication dates are supported by the supplied search artifacts.

The literature interpretation requires substantial corrections.

### SAVAR

[Source-Anchored Visual Autoregression for Extreme Image Compression](https://arxiv.org/abs/2611.11200v1)

The 4,096-entry vocabulary, fixed 12-bit tokens, transmitted BLIP-2 captions, early-scale prefix and semantic-drift discussion are supported.

However, the cached article explicitly describes a **VAR-d36 backbone fine-tuned for reconstruction**, including updates to the autoregressive Transformer and conditioning projections.

The note understates the architecture and training difference from frozen VAR-d16.

### STAC — material omission

[Adaptive Semantic Token Communication for Image Transmission with Generative Completion](https://arxiv.org/abs/2612.42184v1)

The literature note emphasizes an error-free decoded-prefix assumption and misses the paper's actual physical-layer experiments.

The cached full text explicitly evaluates:

- AWGN and Rayleigh fading.
- BPSK, QPSK and 16QAM.
- 5G NR LDPC and Polar coding.
- Recovered-bit BER.
- End-to-end PSNR and SSIM across the BER waterfall.
- Reconstruction degradation from token errors at low SNR.

Figures 14–17 are directly relevant.

Equation 7 describes available information-bit capacity and includes a floor operation. It does not establish universally error-free decoded tokens.

The narrower distinction concerning residual-error-aware Bayesian visual-token inference versus a matched short-blocklength FEC receiver may remain scientifically useful. The note must acknowledge STAC's noisy-link and real coding experiments.

### RSGP

[Recursive Spectral Graph Partitioning Coding for Index Assignment in Semantic Communications](https://arxiv.org/abs/2611.21238v1)

The spectral assignment method, hierarchical protection motivation and Banking77/MTEB domain are supported.

The assertion that the particular frozen VAR-d16 codebook has almost no useful binary-index geometry is not established by R45-V1. That property needs a direct codebook measurement.

Zero additional transmitted bits is plausible for fixed shared remapping. Zero computational overhead is too strong, given the assignment construction, lookup and inverse-mapping requirements.

### EAAR and finite-alphabet action risk

The stored abstracts support the broad methodological descriptions. Their relevance is conceptual.

The literature note's `11/14` statement must become `10/14`.

**Literature verdict: `PASS_WITH_AMENDMENTS`**, with the STAC correction mandatory before any novelty claim.

---

# Part IV — Compute accounting

## 20. Independent total charge

| Attempt | GPU | Wall seconds | GPU-minutes |
|---|---:|---:|---:|
| C1 superseded | 0 | 541.000 | 9.016667 |
| C1 official supervisor | 0 | 1,121.669855 | 18.694498 |
| V1 failed | 2 | 58.000 | .966667 |
| V1 successful | 2 | 163.422 | 2.723700 |
| **Total** | | **1,884.091855** | **31.401531** |

Track totals:

- **R45-C1:** 27.711164 GPU-min.
- **R45-V1:** 3.690367 GPU-min.
- **R45 combined:** 0.523359 GPU-hours.

The C1 child measurement is already contained in the supervisor wall charge and must not be added again.

The R44 reported cumulative window of approximately 1.9664 hours would become approximately **2.4898 / 6.00 GPU-hours** after R45, assuming no other intervening charges.

V1 represents approximately 11.75% of the recorded R45 GPU-minute charge. The `~20%` designation should be described as intended research allocation.

### 20.1 Resource compliance — unresolved breach

The pre-run working [QUEUE.json, lines 6940–6959](QUEUE.json#L6940-L6959) lists the following budgets.

| Track | Working queue cap | Successful attempt | Including failed/superseded attempt |
|---|---:|---:|---:|
| C1 | 15.0 min | **18.6945** | **27.7112** |
| V1 | 5.0 min | 2.7237 | 3.6904 |

The C1 supervisor independently sets a 1,200-second limit.

The official attempt alone exceeds the recorded working-queue cap by **221.669855 seconds**. Including the superseded attempt gives an excess of **762.669855 seconds**.

The R44 advisor report also projected approximately 6–10 GPU-min for C1 and at most three for V1.

I distinguish the evidence carefully:

- The working queue is dated before execution and explicitly says `gpu_minutes_cap=15.0`.
- The committed Git copy of `QUEUE.json` is stale and still describes R27.
- The committed R44 advisor report does establish the earlier smaller budget expectations.
- I found no independent prospective authorization in the reviewed artifacts for replacing the C1 working-queue cap with 20 minutes.

Consequently, the statement that the official attempt satisfied its own supervisor limit is accurate. Broader budget compliance is **unproven and apparently violated**.

The original R28 and R32 cumulative limits also cannot be retrospectively reinterpreted as having been satisfied by R45.

The superseded and failed attempt charges are retrospective declarations. Their arithmetic reconciles, but equivalent immutable supervisor evidence was not supplied.

---

# Part V — R46 confirmation lock

## 21. Section 4 is not a sufficiently sharp preregistration

**Do not unseal ALOI-CONFIRM under the current language.**

The following defects must be corrected prospectively.

### 21.1 Preserve the original R28 track exactly

The binding [S2 amendment](rounds/R28/reviews/R28_S2_amendment_codex.md) and [R28 scientific gates](rounds/R28/reviews/R28_adversarial_review.md#L320-L384) remain the appropriate references for the original track.

The following must be explicit.

| Item | Required binding definition |
|---|---|
| Optical level | L2, no reselection |
| Acc1 reference | \(6007/36000\) |
| CALIB Acc1 | \(5972/36000\) |
| Confirmation eligibility | \([3307/36000,8707/36000]\), inclusive |
| CALIB-to-confirm shift | Absolute difference ≤ .10 |
| Receiver | `feature_avg` |
| Temperature | `subset_beta` |
| Pair | `110` |
| Weight | .23 |
| History | 16 |
| Bootstrap | 20,000 paired object draws, PCG64 seed 20261229 |
| Utility | Original normalized accuracy-equivalent utility |

The rounded values `.0919`, `.2419` and `.1659` are acceptable for display only.

Eligibility should use exact counts, including exact fractional treatment of classification ties. The historical R28 audit already documented a boundary-rounding counterexample.

If optical eligibility fails, the verdict must be `OUT_OF_REGIME_INCONCLUSIVE`, with no substitution or relabeling.

The original R28 track must also preserve:

- **Gate A.** Full−Six ≥ .001, positive paired lower bound, positive results for all five seeds, conditional-shuffle removal requirements and positive Full−Static lower bound.
- **Gate B.** \(T\ge .10\), positive lower bounds for \(T,R,A,B\), negative upper bound for \(J\), the registered FA/common-pose \(\kappa_3\) contrast and both zero-degree controls.
- **Gate C.** Actual matched-budget packet serialization, INT8 fidelity, retained Full−Six advantage and the specified paired interleaver evaluation.
- All mandatory receiver, calibration, spacing, raw-evidence and self-replay requirements.

The claimed weak behavior of common-pose or the strong receiver at `.23` is an auxiliary prediction. Neither replaces the originally registered feature-average gate.

### 21.2 Freeze the new two-axis track separately

The new registration should explicitly fix the following.

| Component | Proposed unambiguous lock |
|---|---|
| Dataset | ALOI-CONFIRM, exactly 100 previously sealed objects |
| Primary level | L2 |
| View assignment | `0::3 / 1::3 / 2::3` |
| Spacing | 60° |
| Optical realizations | 3 |
| Seeds | 2401–2405 |
| Receiver | FA/CP hybrid |
| Mask order | `001,010,011,100,101,110,111` |
| Frozen route | `FFCFFCC` |
| Primary pair | `110` |
| Required sensitivity | Separately report `101` |
| Calibration mode | `subset_beta` |
| History | \(H=16\) |
| Primary weight | .20 |
| Secondary ladder | .15 and .25 |
| Supplementary weights | .16 and .23, clearly labeled |
| Sampling unit | Physical object |
| Uncertainty | Fixed draw count, seed, ordering and quantile convention declared before release |

The original R45 `CONFIRM` proposal omits the explicit primary beta mode. This omission is particularly dangerous given the confirmed beta bug.

### 21.3 Resolve what “frozen from CALIB” means

Two materially different experiments are currently conflated.

1. Transfer the CALIB-fitted beta values, receiver routing and decision thresholds unchanged.
2. Freeze the receiver structure and algorithm, then refit permitted nuisance parameters on the CONFIRM objects' designated calibration viewpoints.

R28 specifies fitting on the designated confirmation calibration views. A fully transported CALIB policy tests a different scientific hypothesis.

The new track must state, parameter by parameter, which values are transferred and which may be re-estimated. This includes beta fits, static action, posterior decision threshold, feedback policy and interleaver choice.

No eval labels, eval utilities, eval interval roots or eval-derived oracle decisions may enter policy construction.

### 21.4 Make the four new predictions objectively falsifiable

#### Prediction ① — switching geometry

“Feature averaging is to the left and common pose is to the right” is ambiguous because the intervals overlap.

For example, the current CALIB configuration has FA containing `.20` and common pose narrowly excluding it.

A precise interpretation could require:

\[
w_L^{FA}<w_L^{SR}<w_L^{CP}
\]

\[
w_H^{FA}<w_H^{SR}<w_H^{CP}
\]

\[
w_L^{SR}<0.20<w_H^{SR}.
\]

The matching pair for each comparator must be specified.

If the claim includes numerical prediction of the endpoints near `[.145,.250]`, preregister an error tolerance. Otherwise, expressly classify those numbers as descriptive predictions.

The current source uses **strict** interior membership. Report notation and equality handling should agree.

#### Prediction ② — positive policy gains

Require at the unique primary configuration

\[
L_{95}(\Delta_{\rm Full-Static})>0
\]

and

\[
L_{95}(\Delta_{\rm Full-Six})>0.
\]

Specify that both are paired object-bootstrap intervals under frozen policies, in raw nats.

If a minimum scientifically meaningful effect is required, set it before release. Do not choose it after examining CONFIRM.

#### Prediction ③ — D retention

Define explicitly

\[
r_D=
\frac{U_D-U_{\rm Static}}
{U_{\rm Full}-U_{\rm Static}}.
\]

Require a positive denominator and specify the disposition of zero, negative or effectively zero gains.

Decide prospectively whether the requirement is:

- A point estimate of at least 95%, or
- An inferential noninferiority result.

For the latter, the linear paired margin

\[
L_{95}\left[
(U_D-U_{\rm Static})
-0.95(U_{\rm Full}-U_{\rm Static})
\right]>0
\]

is preferable to a poorly behaved bootstrap ratio.

Retain uncapped ratios above one.

#### Prediction ④ — decomposition

Correct `fixed_beta1` before defining this gate.

The current phrase “strong negative interaction” has no numerical magnitude requirement. Declaring \(J<0\) specifies a direction only.

Freeze whether success requires point signs, confidence-bound signs, effect-size thresholds or the complete original Gate B.

A new exploratory \(T>0,J<0\) finding must never be substituted for the registered R28 mechanism claim.

### 21.5 Define the final decision function

Section 4 does not specify how failures combine.

Before unsealing, register:

- Whether predictions ①–④ are conjunctive.
- Whether optical eligibility gates both tracks.
- The treatment of missing fits, nonfinite values and zero denominators.
- Treatment of unexpected sign reversals and exact ties.
- Whether isolated secondary findings require multiplicity correction.
- Separate verdicts for the original and new tracks.
- Explicit prohibition on using one successful track to rescue the other's failed primary claim.
- A single authorized confirmation attempt, with failure-path custody and charging rules.

The `w=.23` legacy prediction of “near zero” must either receive an explicit equivalence margin or remain a descriptive forecast. A confidence interval crossing zero does not establish equivalence.

---

## 22. Mandatory remediation before any CONFIRM access

| Priority | Required action |
|---|---|
| **P0** | Preserve the existing R45 artifacts and issue a separately attributed invalidation amendment. |
| **P0** | Replace literal `1.0` with fitted singleton beta for all applicable fixed-temperature receivers. |
| **P0** | Verify equality of all fixed/subset singleton utilities and accuracies. Export beta objectives, gradients and sufficient scoring evidence. |
| **P0** | Regenerate the affected 90 fixed-temperature rows and three registered decompositions under a prospectively authorized CALIB-only execution. |
| **P0** | Publish the missing strong-receiver `101` comparison and disclose the abandoned 50/50 object split. |
| **P0** | Resolve the recorded resource-cap discrepancy before authorizing further computation. |
| **P0** | Register the complete R46 mathematical and procedural decision rules, including the original R28 gates. |
| **P0** | Independently verify the final execution, storage, firewall, monitoring and replay implementation before unsealing. |
| **P1** | Correct deterministic rho endpoint handling and preserve degenerate cases explicitly. |
| **P1** | Narrow the preprocessing and continuous-monitoring claims to the actual verified scope. |
| **P1** | Correct the V1 `10/14` count in the report, literature note and figure. |
| **P1** | Record V1 sorted-ID bootstrap ordering, prompt differences, BF16 ties and uncertainty limitations. |
| **P1** | Correct the STAC and SAVAR literature comparisons. |

---

# 23. Final binding judgment

## R45-C1 — `INVALID_BUG_FOUND`

The `fixed_beta1` implementation error is established directly from source and confirmed numerically across every stored singleton comparison. The R28 mechanism-replication claim must be withdrawn.

The following findings can be preserved as **CALIB-only diagnostic evidence**:

- L2 uniquely qualifies under the amended S2 operating-point rule.
- The subset-calibrated L2 receiver selects `FFCFFCC`.
- The selected `110`, \(w=.20\) result has reproducibly positive Full−Static and Full−Six bootstrap intervals.
- D captures approximately 97.7% of the measured Full gain in that configuration.
- The external monitor provides credible positive independent measurements during model execution.

## R45-V1 — `PASS_WITH_AMENDMENTS`

The principal paired readability degradation of **−18.75 percentage points, 2 wins versus 14 losses, exact \(p=.0041809082\)** is independently reproduced.

The MCQ masking count must be corrected to **10/14**, and the scientific interpretation must remain restricted to this particular frozen-reader diagnostic.

## R46 — `NO-GO`

**ALOI-CONFIRM must remain sealed.**

The new dataset is still scientifically valuable. Its irreversible confirmation opportunity should not be consumed by a runner with an established temperature-control bug, an unresolved resource authorization discrepancy and a partially specified decision rule.

**Overall binding verdict: `INVALID_BUG_FOUND`.**