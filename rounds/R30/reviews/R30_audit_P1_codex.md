# R30-AUDIT-P1 — Independent forensic audit

## Binding verdict — `VALID_WITH_MINOR_NOTES`

**Uphold `STOP_S2_INSUFFICIENT_HEADROOM`, the S3 magnitude failure, the S4 engineering failure, and the genuine unscaled Q finding.**

The independent reconstruction found **no material numerical defect, future-target leakage, metadata undercharging, or confound that changes the registered verdict**. There are several reporting inaccuracies, a floating-point tie-breaking ambiguity, and limitations in the resource evidence that prevent an unconditional contract-exact certification.

I performed the audit strictly read-only, using the specified Python runtime and independent verification code supplied through Python commands. I did not import or execute either audited script, modify files, run Git commands, access the network, or open locked holdouts.

## 1. Integrity and resource verification

**All 9 of 9 ledger entries passed SHA-256 and byte-size verification**, including both private input slices.

| Ledger entry | Bytes | SHA-256 |
|---|---:|---|
| `run_r30_p1.py` | 47,088 | PASS |
| Custodian script | 10,180 | PASS |
| Manifest | 21,174 | PASS |
| Private ν=0.001 input | 3,158,032 | PASS |
| Private ν=0.1 input | 3,158,032 | PASS |
| `raw_metrics.npz` | 1,407,777 | PASS |
| `per_trajectory_eval.csv` | 184,820 | PASS |
| `summary.json` | 28,354 | PASS |
| `compute_charge.jsonl` | 289 | PASS |

The contract and `REPORT.md` are outside the ledger. Their contents therefore lack ledger-based integrity protection.

| Resource | Recorded or independently verified | Ceiling | Result |
|---|---:|---:|---|
| Network transfer | 15,352,528 B / 14.6413 MiB | 512 MiB | PASS on receipt |
| CPU | 0.27986 core-min | 45 | PASS on receipt |
| GPU | 0.0 min | 0 | PASS |
| Peak RSS | 1,635.898 MiB | 2,048 MiB | PASS on receipt |
| Raw evaluation trajectories | 384 | 384 | PASS |
| Locked holdouts | 0 recorded | 0 | No access found |
| Training | None | None | PASS |

**Evidence limitations.** The custodian explicitly requests trajectories 0–255. Its last explicit trajectory byte is 210,049,023, below trajectory 256's starting byte of 210,765,824. Both saved slices contain exactly the expected indices.

However, historical network activity cannot be conclusively reconstructed from these artifacts. The custodian's metadata reader lacks strict response-range validation, failed transfers are not completely accounted for, and the transfer ceiling is checked after each regime. Custodian CPU and peak memory are also absent from the compute receipt.

I found no evidence of forbidden access or an actual ceiling violation. Absolute historical certification requires evidence beyond the supplied receipts.

## 2. Section 2A–2F compliance

| Section | Independent finding | Assessment |
|---|---|---|
| **2A — Data** | 256 identical rounded IC vectors across viscosities, 64 calibration ICs, 192 unique evaluation ICs per regime, zero calibration overlap | PASS |
| **2A — Solver** | Correct local Rusanov flux, periodic boundaries, centered ν/π diffusion, 64 Euler steps, dx=1/64, recorded Δt=0.050000011920928955 | PASS |
| **2A — Codec** | Correct orthonormal Haar decomposition, spatial grouping, bit widths, calibration-only maxima, nearest-even rounding and symmetric saturation | PASS |
| **2B — Bits** | Exact 121+7+256, 123+5+256 and 128+0+256 allocations | PASS |
| **2B — Operations** | Correct 38 forecast inputs per base. Receiver results reuse cached forecasts. Identical physical operation schedules are not independently demonstrated | QUALIFIED |
| **2C — Selectors** | Correct objectives and signs, causal proxy selection, calibration-only fixed choices, retrospective oracles isolated | PASS with tie note |
| **2D — Metrics** | Correct normalization, centering, aggregate ratios, paired bootstrap and within-replicate joint minima | PASS |
| **2E — Stops** | All four decisions independently reproduced | PASS |
| **2F — Resources** | Recorded values within ceilings, with incomplete acquisition evidence | QUALIFIED |

### Bit-level and receiver challenge

I independently tested all 28 omission pairs and all four possible slot erasures for every evaluation trajectory.

- **43,008 XOR recovery cases passed**, with zero bit errors.
- Independent protected-block packing and unpacking passed.
- Reconstructing the receiver input using only the protected base and retained groups reproduced forecast MSE within **1.11 × 10⁻¹⁶**.

No hidden transmitter residuals or unsent target information are required to obtain the reported performance.

The implementation performs genuine parity verification. Its fixed-operation claim should nevertheless be described as modeled accounting. [Implementation lines 618–622](experiments/R30-P1_pde_signed_cancellation/run_r30_p1.py#L618) explicitly perform parity verification for the two parity arms, without demonstrating equivalent dummy operations for every other selector.

## 3. Independent raw-data reconstruction

I exceeded the requested stratified subset and reconstructed **all 384 evaluation trajectories**, including trajectories 64, 189 and 200 in both regimes, together with the calibration passes.

The independent implementation used separately constructed Haar operations, periodic ghost-cell flux calculations, combinatorial enumeration of perfect matchings, independent bit packing, and independently evaluated selector objectives.

It recovered exactly 105 matchings, 28 edges, and 15 appearances per edge.

| Reconstructed quantity | ν=0.001 maximum absolute difference | ν=0.1 maximum absolute difference |
|---|---:|---:|
| `I_aM_121` | 0 | 0 |
| `R_aM_121` | 0 | 0 |
| `S_aM_121` | 0 | 0 |
| `P_fx_aM_121` | 0 | 0 |
| `neg_R_aM_121` | 0 | 0 |
| `pair_R_123`, `pair_P_fx_123` | 0 | 0 |
| `R_aM_128`, `pair_R_128` | 0 | 0 |
| All 14 NPZ arm losses | 0 | 0 |
| All 14 CSV arm losses | 0 | 0 |
| Recorded selector-index discrepancies | 0 | 0 |

All **5,376 trajectory-arm losses** matched exactly.

### Numerical integrity

| Check | ν=0.001 | ν=0.1 |
|---|---:|---:|
| Maximum total CFL | 0.141893643 | 0.318249178 |
| Maximum mass error | 4.44e−16 | 4.44e−16 |
| Maximum input-MSE spread | 4.16e−17 | 5.55e−17 |
| Maximum negative-control R spread | 4.16e−17 | 1.11e−16 |
| Maximum negative-control I spread | 5.55e−17 | 8.33e−17 |
| Best fixed matching index | 63 | 52 |
| Fixed omission pair | (5, 7) | (6, 7) |

All numerical S1 checks pass comfortably.

## 4. Independent bootstrap and binding decisions

I independently reconstructed the bootstrap using paired cluster multiplicity matrices, PCG64 seed 30802, 2,000 replicates, and explicit linear percentile interpolation.

All arm summaries, points, lower bounds, confidence intervals, bootstrap means, bootstrap standard deviations, joint comparator minima and stop decisions were checked.

- Maximum absolute difference across registered bootstrap metrics was **2.11 × 10⁻¹⁵**.
- Maximum difference including auxiliary linearity diagnostics was **1.36 × 10⁻¹⁴**.
- All 14 primary report table rows agreed at their displayed precision.

### Recomputed principal results

| Metric | Primary point | Primary LB95 | Secondary point | Secondary LB95 |
|---|---:|---:|---:|---:|
| Q | 0.738921 | 0.564763 | 0.952398 | 0.875036 |
| Oracle vs random | +0.649612% | +0.513992% | +0.026531% | +0.012620% |
| G S3 joint | +0.530978% | +0.421319% | +0.014581% | +0.006631% |
| G S4 joint | −20.595974% | −26.095485% | −0.874427% | −3.639894% |

### Binding primary verdict

| Gate | Independent result | Decision |
|---|---|---|
| S1 | Integrity requirements satisfied | **PASS** |
| S2 | Oracle headroom 0.649612% < 5% | **FAIL — binding stop** |
| S3 | Q passes, joint LB 0.421319% < 5% | **FAIL** |
| S4 | Point −20.595974%, LB −26.095485% < −1% | **FAIL** |

Sign-blinded selection was the strongest S3 comparator in every primary bootstrap replicate. Adaptive parity was the strongest S4 comparator in every primary replicate.

## 5. Hostile sensitivity tests

### Saturation and outlier removal

The report's description of 186 “unsaturated” trajectories is inaccurate. Those subsets exclude coarse-band maximum exceedances while retaining detail-band exceedances.

| Exclusion criterion | Primary retained | Secondary retained |
|---|---:|---:|
| No coarse-band maximum exceedance | 186 | 186 |
| No actual post-rounding saturation in any band | 182 | 174 |
| No maximum exceedance in any band | 177 | 174 |
| Shared IC subset without any exceedance in either regime | 168 | 168 |

The primary coarse exceedance set is `[98,134,139,199,200,211]`. The secondary set is `[98,139,199,200,211,244]`.

Independent sensitivity results follow.

| Primary diagnostic | Q | Oracle gain | S3 joint LB | S4 joint point |
|---|---:|---:|---:|---:|
| Registered full evaluation | 0.7389 | 0.650% | 0.421% | −20.60% |
| Remove coarse exceedances | 0.7384 | 0.812% | 0.586% | −26.66% |
| Remove all actually saturated cases | 0.7375 | 0.812% | 0.580% | −26.00% |
| Remove all subband exceedances | 0.7353 | 0.832% | 0.597% | −26.17% |
| Shared clean 168-IC subset | 0.8430 | 0.793% | 0.596% | −26.48% |

**No tested exclusion changes any binding outcome.**

### Quantization convention

The implemented symmetric range ±(2ᵇ⁻¹−1) is a valid signed symmetric convention. I additionally recomputed both regimes with a 2ᵇ⁻¹ scale denominator.

| Primary quantizer | Q | Oracle gain | S3 LB | S4 point |
|---|---:|---:|---:|---:|
| Registered symmetric | 0.7389 | 0.650% | 0.421% | −20.60% |
| Alternative symmetric scale | 0.7191 | 0.652% | 0.419% | −20.66% |
| Alternative two's-complement range | 0.7191 | 0.655% | 0.424% | −20.72% |

All retain the same decisions.

### Fixed parity calibration ambiguity

[Implementation lines 577–582](experiments/R30-P1_pde_signed_cancellation/run_r30_p1.py#L577) minimize calibration-average `pair_R` for fixed omission.

Using calibration-average `pair_P_fx` instead selects the same primary pair `(5,7)`. The secondary pair changes from `(6,7)` to `(3,7)`. Neither regime's gate outcomes change.

I also tested a stricter interpretation giving the fixed and parity comparators the common 121-bit base. Primary S4 remains a decisive failure at −20.47%.

### Lexicographic ties

The code correctly resolves exact float64 ties by first lexicographic index.

However, an independent exact arithmetic comparison of quantized coefficient energies revealed mathematically tied source-energy objectives separated by floating-point rounding.

- Primary — 19 different selections under exact-real tie resolution.
- Secondary — 12 different selections.
- Maximum relative objective difference — 2.22 × 10⁻¹⁶.

The primary source-energy improvement changes from 0.73552% to 0.73768%. The S3 joint bound remains unchanged.

This is a reproducibility caveat under the registered float64 convention. It does not invalidate the mechanism result.

## 6. Failure-case forensics and required report narrowing

### Trajectory 189 — confirmed nonlinear failure

The primary signed selector loses to random by 5.9063 × 10⁻⁶ MSE. Its signed prediction instead anticipates an improvement of 3.5571 × 10⁻⁵.

Independent decomposition confirms that nonlinear interaction terms reverse the prediction. The dominant correction comes from the interaction between the nonlinear residual and existing forecast error.

Trajectory 189 contributes **42.33% of the primary Q residual numerator**. Removing it increases Q to 0.8381. Primary leave-one-out Q remains between 0.7314 and 0.8381.

### Trajectory 200 — confirmed secondary leverage

This trajectory contributes **58.91% of secondary signed aggregate MSE** and **96.35% of the secondary Q residual numerator**. Removing it raises secondary Q to 0.99815.

The registered aggregate remains valid. Secondary scientific interpretation must acknowledge this leverage.

### Claims requiring correction

| Report location | Required narrowing |
|---|---|
| [Line 6](experiments/R30-P1_pde_signed_cancellation/REPORT.md#L6) | The custodian fetches t=0 and the contiguous range t=20–25, retaining 0, 20 and 25. The “ONLY” acquisition claim is false. |
| [Line 32](experiments/R30-P1_pde_signed_cancellation/REPORT.md#L32) | Q uses a fixed unit slope with no fitted rescaling. The phrase “zero fitted slope” is misleading. |
| [Line 34](experiments/R30-P1_pde_signed_cancellation/REPORT.md#L34) | The 191/192 win count includes a rounding-only win on trajectory 76, where all 105 losses are identical. At 1e−12 tolerance, there are 189 wins, two ties and one loss against random. |
| [Lines 57–61](experiments/R30-P1_pde_signed_cancellation/REPORT.md#L57) | Replace “unsaturated” with “within the coarse-band calibration maximum.” Detail-band clipping remains in those subsets. |
| [Line 78](experiments/R30-P1_pde_signed_cancellation/REPORT.md#L78) | Adjacent groups dominate primary interactions, accounting for 99.598% of absolute pairwise dot products. Nonadjacent interactions are measurable. The claimed strict propagation-width explanation is unsupported. |
| [Line 79](experiments/R30-P1_pde_signed_cancellation/REPORT.md#L79) | The tested calibration-selected fixed parity comparator loses in aggregate. This does not prove content adaptation is necessary. Nine of 28 retrospective static omission choices beat signed selection in primary aggregate MSE. Those choices are exploratory and unavailable for operational selection. |

The primary adaptive-parity advantage remains genuine. Trajectory 234 is its sole primary loss against signed selection.

## Final disposition

**`VALID_WITH_MINOR_NOTES`**

- **Uphold** `STOP_S2_INSUFFICIENT_HEADROOM`.
- **Uphold** S3 and S4 failures.
- **Accept** the registered unscaled Q finding as evidence that signed interactions explain substantial matching-dependent forecast-error variation in this pilot.
- **Reject** any inference of engineering superiority, general physical necessity, or complete historical resource certification from these artifacts.

The numerical result survived independent reconstruction of every evaluation trajectory and all tested implementation ambiguities. The report corrections above are warranted before treating it as a definitive scientific record.