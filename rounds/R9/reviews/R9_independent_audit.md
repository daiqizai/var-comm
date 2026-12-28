# R9-AUDIT — Independent scientific audit

**Scope:** R9-P1 executable redundancy and R9-P2 diffusion order reversal  
**Execution:** Read-only, CPU, specified frozen Python 3.10 interpreter  
**Disposition:** Both experimental kills upheld. Confirmation remains blocked.

## 1. Executive verdict

| Audit criterion | R9-P1 | R9-P2 |
|---|---|---|
| Numerical reproduction | **PASS** | **PASS** |
| Analytical controls | PASS | PASS |
| Raw-record recomputation | PASS | PASS |
| Simultaneous bootstrap | PASS | PASS |
| Registered gate mismatches | 0/7 | 0/8 |
| Registered gates passed | 5/7 | 6/8 |
| Scientific disposition | **KILL UPHELD** | **KILL UPHELD** |
| Confirmation authorization | **BLOCKED** | **BLOCKED** |

**Holdout integrity — 0/16 recorded or evidenced opens.** Both experiment guard logs report zero violations. The reviewed source and input paths support that finding. Historical filesystem access beyond the recorded processes cannot be conclusively certified from Python audit logs alone.

**Material independent finding:** Extending the requested 256-source RK45 check to all 16,384 DEV sources uncovered small finite-integration discrepancies. They leave both primary calibrated decision contrasts, the zero reversal count and the scientific verdict unchanged.

---

## 2. R9-P1 — Executable redundancy

### 2.1 Stage A — Exact reproduction

**PASS.** Independently evaluated all 12 miniature configurations using exact rational arithmetic and expected maximum bucket mass.

| Tag bits | Gain, k=1 | Gain, k=2 | Gain, k=8 |
|---:|---:|---:|---:|
| 2 | 0 | 7.031250 | 20.685882 |
| 4 | 0 | 2.746582 | 13.873210 |
| 8 | 0 | 0.193790 | 1.325366 |
| 12 | 0 | 0.012201 | 0.085283 |

All gains are percentage points. All stored exact fractions and floating-point accuracies matched.

- Exhaustive skewed-mass enumeration over \(4^6=4,096\) syntax tables gave exactly \(189/2560=\mathbf{0.073828125}\) pp.
- Independent polynomial-basis GF(16) multiplication and syndrome inversion recovered **7,168/7,168** erased symbol pairs.
- Every one of the 28 erasure-position pairs produced 256 distinct eight-bit syndromes.

The analytical result is sound under its independent uniform hash assumption. The Stage B implementation uses simple tabulation hashing, whose higher-order dependencies limit direct application of the idealized theorem.

### 2.2 Stage B — Raw-CSV reconstruction

Loaded all 12 session shards, their SHA-256 index, source records, calibration pool, freeze record, interval table, summary and gate verdict.

Verified 12,288 independent DEV sessions, 49,152 session-rate records, 16 hash realizations, zero metadata, zero feedback and total forward costs of 34/36/40/44 bits.

#### Recomputed accuracy and paired differences

Accuracies are percentages. Differences are percentage points.

| Regime | b | E | S | P | C | S_raw | E−S | E−P | E−C | S−S_raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sparse | 2 | 81.01 | 63.51 | 63.53 | 84.13 | 63.53 | 17.50 | 17.48 | −3.13 | −0.02 |
| Sparse | 4 | 93.13 | 64.05 | 63.47 | 96.65 | 63.62 | 29.08 | 29.65 | −3.52 | 0.43 |
| Sparse | 8 | 99.44 | 86.56 | 100 | 100 | 81.50 | 12.88 | −0.56 | −0.56 | 5.06 |
| Sparse | 12 | 99.98 | 98.91 | 100 | 100 | 98.21 | 1.07 | −0.02 | −0.02 | 0.70 |
| Dense | 2 | 3.14 | 3.15 | 3.14 | 3.14 | 3.19 | −0.00 | 0.00 | −0.00 | −0.04 |
| Dense | 4 | 12.55 | 12.33 | 12.14 | 12.58 | 8.50 | 0.22 | 0.41 | −0.03 | 3.82 |
| Dense | 8 | 78.88 | 74.62 | 100 | 100 | 63.80 | 4.27 | −21.12 | −21.12 | 10.81 |
| Dense | 12 | 98.31 | 98.14 | 100 | 100 | 96.67 | 0.18 | −1.69 | −1.69 | 1.46 |
| Trace | 2 | 1.56 | 1.56 | 1.56 | 1.56 | 1.56 | 0.00 | 0.00 | 0.00 | 0.00 |
| Trace | 4 | 6.24 | 6.26 | 6.25 | 6.25 | 6.25 | −0.02 | −0.01 | −0.01 | 0.01 |
| Trace | 8 | 63.06 | 52.27 | 100 | 100 | 63.57 | 10.79 | −36.94 | −36.94 | −11.31 |
| Trace | 12 | 96.85 | 72.41 | 100 | 100 | 96.69 | 24.43 | −3.15 | −3.15 | −24.27 |

#### Recomputed wrong-terminal-state rates

| Regime | b | E | S | P | C | S_raw |
|---|---:|---:|---:|---:|---:|---:|
| Sparse | 2 | 18.99 | 36.49 | 36.47 | 15.87 | 36.47 |
| Sparse | 4 | 6.87 | 35.95 | 36.53 | 3.35 | 36.38 |
| Sparse | 8 | 0.56 | 13.44 | 0 | 0 | 18.50 |
| Sparse | 12 | 0.02 | 1.09 | 0 | 0 | 1.79 |
| Dense | 2 | 96.86 | 96.85 | 96.86 | 96.86 | 96.81 |
| Dense | 4 | 87.45 | 87.67 | 87.86 | 87.42 | 91.50 |
| Dense | 8 | 21.12 | 25.39 | 0 | 0 | 36.20 |
| Dense | 12 | 1.69 | 1.86 | 0 | 0 | 3.33 |
| Trace | 2 | 53.62 | 53.28 | 53.96 | 53.96 | 53.63 |
| Trace | 4 | 51.13 | 49.56 | 52.59 | 52.59 | 51.06 |
| Trace | 8 | 19.87 | 15.23 | 0 | 0 | 19.94 |
| Trace | 12 | 1.67 | 1.16 | 0 | 0 | 1.76 |

#### Independent bootstrap

Reconstructed the complete paired stratified bootstrap using seed `912999`, 19,999 draws, common session weights across arms and rates within each stratum, and the joint maximum absolute standardized deviation.

| Quantity | Independent result |
|---|---:|
| Simultaneous statistics | 364 |
| Critical multiplier | 3.436534558596387 |
| Summary means `max_abs_diff` | **0.0** |
| Interval estimates `max_abs_diff` | **0.0** |
| Bootstrap SE `max_abs_diff` | **0.0** |
| Lower/upper endpoints `max_abs_diff` | **0.0** |
| Gate mismatches | **0/7** |

#### Registered gates

| Gate | Recomputed estimate and simultaneous 95% CI, pp | Verdict |
|---|---|---|
| B1.1 | E−S +29.078 [27.016, 31.139] | PASS |
| B1.2 | E−C −3.520 [−4.362, −2.678], E−P +29.652 [27.465, 31.839] | **FAIL** |
| B1.3 | Sparse−Dense +28.855 [26.705, 31.006] | PASS |
| B1.4 | Trace E−S −0.020 [−0.057, 0.016] | PASS |
| B1.5 | Wrong-state E−C +3.520 [2.678, 4.362] | **FAIL** |
| B1.6 | P exact at 8 and 12 bits | PASS |
| B1.7 | Sparse 2-bit E−S +17.496 [16.016, 18.977] | PASS |

B1.5 and B1.2 reflect the same underlying recovery deficit in Sparse. Their agreement does not provide two independent pieces of mechanism evidence.

### 2.3 Code soundness and causal accounting

**Canonicalizer — PASS.** An independent scalar lexicographic topological sort matched `ring.py` on 10,000 random programs. All 10,000 preserved final counters and successful edge counts. Idempotence also passed.

The dependency graph retains the original order of overlapping counter operations. Swapping independent operations preserves execution for every initial state.

The Trace degradation is mathematically expected. Trace rewards exact instruction order while canonicalization merges distinct commuting orders. Across the 4,096 Trace sessions, I recomputed the mean collision-free canonical-syntax accuracy ceiling as **74.02992249%** under the uniform completion prior. This explains why S reaches only 72.41% at 12 bits while raw syntax reaches 96.69%.

One additional qualification matters in Dense. Every operation succeeds, so even permutations involving overlapping edges produce the same final outcome when their histograms agree. Dense retains substantial semantic equivalence.

**Calibration and sender causality — PASS.** Reconstructed the calibration source streams, frequent-delta bins, all 324 candidate-rate scores and winner selections. Maximum calibration discrepancy was `2.220446049250313e-16`.

`C_active_rank` ranks initially occupied counters first and sums their ranks weighted by successful outgoing transfers. Its transmitted value depends exclusively on the clean program and shared initial state.

The implementation enumerates repairs in batches and selects the clean candidate's tag. The individual encoder calculation has no dependence on erased positions. No receiver-side use of hidden sender state was found.

#### Sparse, four-bit classical comparison

| Encoder | Calibration accuracy | DEV accuracy |
|---|---:|---:|
| GF(16) parity P | 63.8672% | 63.4748% |
| State-blind `C_canon_parity_2` | 65.7992% | **65.2486%** |
| Random outcome hash E | — | **93.1269%** |
| Execution-aware `C_active_rank` | 96.6634% | **96.6471%** |

I additionally evaluated the calibration-selected state-blind candidate on DEV without changing the registered selection.

- E exceeds P by **29.6521 pp**.
- E exceeds the best calibration-selected state-blind candidate by **27.8783 pp**.
- Active rank exceeds that state-blind candidate by **31.3985 pp**.
- Active rank exceeds E by **3.5202 pp**.

The evidence strongly supports the value of execution information. It also establishes that the structured execution-aware checksum outperforms random outcome hashing in this setting.

**Scalar MAP replay — PASS.** Independently simulated 20 DEV frames, covering seven Sparse, six Dense and seven Trace sessions. Enumerated all 256 repairs per frame and independently reconstructed tag tables, parity, outcome grouping and analytical tie averaging.

| Check | Result |
|---|---:|
| Individual decoder evaluations | 4,000 |
| Evaluations containing MAP ties | 1,776 |
| Maximum accuracy/wrong-state discrepancy | `1.1102230246251565e-16` |
| Vectorization or indexing defects detected | 0 |

### 2.4 Stage C — BFCL external diagnostic

**Numerical reproduction — PASS.**

Verified the physically isolated DEV JSONL SHA-256:

`0a68ac4accea5363108cacd1a047ef87f8ba37ae0b1e4e2539380dd9bc1077d5`

The registry's `7215dd924a820d38` prefix matches the **manifest** SHA-256. The manifest contains the correct full JSONL digest. There is no identity inconsistency.

Confirmed 120 sessions, 115 configuration clusters, 31 filesystem sessions and 27 eligible independent filesystem clusters. Sessions 4, 8, 21 and 47 were excluded because their filesystem subsequences contained fewer than three calls.

Replayed all 524 frames using the supplied emulator and repair grammar with an independently implemented scalar decoder, CRC calculation and MAP aggregation.

| Check | Result |
|---|---:|
| Single / double erasure masks | 145 / 379 |
| Valid candidate executions | 623,192 |
| Scalar frame replay `max_abs_diff` | `2.220446049250313e-16` |
| Per-session aggregation `max_abs_diff` | **0.0** |
| Cluster means and percentile CIs `max_abs_diff` | **0.0** |

Reconstructed all 30 frame metrics, 54 session-erasure aggregates and the 19,999-draw cluster bootstrap using seed `912003`.

#### Multiplicity and coverage

| Metric | One erasure | Two erasures |
|---|---:|---:|
| Mean valid repairs | 29.924 | 1,288.054 |
| Mean outcomes | 10.195 | 88.352 |
| Mean repairs/outcome | 4.579 | 26.397 |
| Effective multiplicity | 10.652 | 207.681 |
| True sequence supported | 79.47% | 61.80% |
| True outcome supported | 87.46% | 75.60% |
| Multiple true-outcome repairs | 47.04% | 57.18% |
| Multiple strict-outcome repairs | 29.33% | 40.66% |

#### Recovery and paired percentile intervals

| Lost | b | E % | S % | P % | E−S, pp [95% CI] | E−P, pp [95% CI] |
|---:|---:|---:|---:|---:|---|---|
| 1 | 2 | 71.52 | 67.53 | 67.60 | 3.99 [2.16, 6.01] | 3.92 [2.21, 5.79] |
| 1 | 4 | 79.61 | 70.82 | 71.51 | 8.79 [5.35, 12.78] | 8.10 [3.18, 13.47] |
| 1 | 8 | 86.73 | 77.71 | 77.55 | 9.03 [4.11, 15.12] | 9.18 [3.88, 15.53] |
| 2 | 2 | 45.65 | 39.55 | 39.86 | 6.10 [4.17, 8.12] | 5.79 [3.78, 7.91] |
| 2 | 4 | 56.22 | 41.51 | 41.67 | 14.71 [10.56, 19.09] | 14.55 [9.93, 19.36] |
| 2 | 8 | 72.13 | 48.20 | 46.38 | 23.92 [17.19, 31.01] | 25.74 [17.15, 35.23] |

#### Scientific limitations

1. **Emulator fidelity.** The local 19-operation filesystem implements specific conventions for working directory, overwrite behavior, sorting, acknowledgements and return formats. The isolated records contain no reference execution outputs. Official GorillaFileSystem equivalence remains unverified.
2. **Candidate support.** The grammar uses surviving vocabulary and simulated filesystem contents. Missing novel strings and arguments exclude many true programs. Uniform weighting over generated repairs is a modeling assumption.
3. **Outcome definition.** Terminal state plus final return discards intermediate observations. Requiring all returns substantially reduces multiplicity and recovery.
4. **Baseline strength.** Stage C parity is an XOR/CRC projection of 4,096-bit slots. It lacks the ring's MDS guarantee. The strongest structured execution-aware Stage B baseline is absent.
5. **External validity.** Only 27 independent eligible clusters contributed to inference. The intervals are pointwise percentile intervals. Stage C supports a diagnostic claim about this emulator and grammar.

**R9-P1 scientific disposition — KILL UPHELD.** The BFCL diagnostic cannot override B1.2 and B1.5.

---

## 3. R9-P2 — Diffusion order reversal

### 3.1 Stage A — Analytical controls

**PASS.**

| Control | Independent result |
|---|---|
| Bistable positive crossing | 1.9150080481545384 |
| Bistable at 0.5 / 3 | +0.424234 / −1.009890 |
| Heterogeneous-linear | +0.097134 / −0.226365 |
| Contracting nonlinear | +0.119694 / −0.703956 |

Independent inverse-CDF transport reproduced the population contrasts below.

| d | Raw | Calibrated |
|---:|---:|---:|
| 0.25 | +0.044472 | +0.029273 |
| 0.5 | +0.066516 | +0.058981 |
| 1 | −0.025208 | +0.121310 |
| 2 | −0.567620 | +0.265436 |
| 3 | −0.950899 | +0.436723 |

Maximum inverse-CDF contrast discrepancy was `8.43991543320044e-13`. Independent midpoint shooting at 64, 128 and 1,024 steps agreed within `2.11e-14`.

The requested calibrated starting value of +0.0293 corresponds to **d=0.25**. At the registered low amplitude 0.5, the calibrated contrast is +0.058981.

#### Analytical expansion

For \(b=-\log 9\) and \(\ell=b+2x/\sigma^2\),

\[
\frac{d\ell}{d\sigma}
=-\frac{\ell-b}{\sigma}
-\frac{2\tanh(\ell/2)}{\sigma^3}.
\]

Consequently,

\[
\partial_\ell\frac{d\ell}{d\sigma}
=-\frac1{\sigma}
-\frac{\operatorname{sech}^2(\ell/2)}{\sigma^3}.
\]

Integrating the variational equation in decreasing noise gives

\[
\frac{\partial\ell_{\sigma_2}}
{\partial\ell_{\sigma_1}}
\geq \frac{\sigma_1}{\sigma_2}=2.5.
\]

The initial \(2d\) separation expands to at least \(5d\). Opposite late kicks remove \(2d\), leaving at least \(3d>0\). Subsequent scalar transport preserves order.

**B4.6 is analytically and numerically verified.**

### 3.2 Stage B — Raw-record and bootstrap reconstruction

Loaded the primary source CSV, complete sweep, interval table, freeze record, verification JSON, gate verdict and cached continuous outputs.

Independently regenerated all DEV source assignments and Gaussian noise. Confirmed **1,639 rare and 14,745 common sources**. Every primary 64-step and 128-step mask and stored separable contrast matched its corresponding cached output.

Reconstructed the complete 848-statistic bootstrap family using 19,999 paired resamples and seed `[902,3001]`, recomputing class denominators in each draw.

| Quantity | Independent result |
|---|---:|
| Critical multiplier | 3.994505579769508 |
| Primary decision-derived statistics | 208 |
| Primary estimates `max_abs_diff` | **0.0** |
| Primary bootstrap SE `max_abs_diff` | **0.0** |
| Primary CI endpoints `max_abs_diff` | **0.0** |
| Complete 848-statistic family `max_abs_diff` | `7.389644451905042e-13` |
| Gate mismatches | **0/8** |

The full-family discrepancy occurs in continuous log-odds arithmetic and is consistent with floating-point reduction order.

#### Primary calibrated contrasts

| Metric | d=0.5 | d=3.0 |
|---|---:|---:|
| D, pp | +7.287598 | +47.467041 |
| D simultaneous 95% CI | [6.4694, 8.1058] | [45.9026, 49.0315] |
| D_sep, pp | +9.381104 | +55.029297 |
| J, pp | −2.093506 | −7.562256 |
| D128−D64, pp | 0 | 0 |
| Positive order decisions | 1,194 | 7,777 |
| Negative order decisions | 0 | 0 |

The registered interaction gap is exactly

\[
J(0.5)-J(3)=\frac{896}{16,384}
=\mathbf{5.46875\ pp}.
\]

Its simultaneous 95% interval is **[4.514700, 6.422800] pp**.

The registered within-instance reversal count is **0/16,384**. Its empirical bootstrap band is [0,0]. That degenerate band provides no proof of a zero population reversal probability.

#### Rare-fact, common-fact and balanced error

PM denotes early-positive/late-negative ordering. MP denotes its reverse.

| d | Metric | PM % | MP % | PM−MP, pp [simultaneous 95% CI] |
|---:|---|---:|---:|---|
| 0.5 | Rare FNR | 51.6168 | 65.8328 | −14.2160 [−17.6569, −10.7751] |
| 0.5 | Common FPR | 10.8308 | 4.3133 | +6.5175 [5.6983, 7.3366] |
| 0.5 | Balanced error | 31.2238 | 35.0731 | −3.8493 [−5.6173, −2.0812] |
| 3 | Rare FNR | 12.6297 | 82.8554 | −70.2257 [−74.7285, −65.7230] |
| 3 | Common FPR | 45.9749 | 1.0376 | +44.9373 [43.2971, 46.5774] |
| 3 | Balanced error | 29.3023 | 41.9465 | −12.6442 [−15.0409, −10.2476] |

The factual consequence is substantial. The high-amplitude ordering trades fewer rare misses for substantially more common false alarms.

### 3.3 Independent ODE, score and bisection audit

Implemented independent four-mode Gaussian log weights, posterior means, log-sum-exp fact odds, calibrated bisection and SciPy RK45 integration using `rtol=1e-10`, `atol=1e-12`.

The implementation used the four centroids directly, independently of the experiment's factored score formulas.

#### Requested random sample

Random seed `909`, 256 distinct DEV sources, all four conditions, both primary amplitudes and all seven arms.

| Comparison | Result |
|---|---:|
| RK45 versus saved 64-step decisions | **0/14,336 mismatches** |
| RK45 versus saved 128-step decisions | **0/14,336 mismatches** |
| Independent calibrated impulse residual | ≤ `2.842171e-14` |

The supplied verification diagnostics were also reproduced.

| Diagnostic | Reproduced value |
|---|---:|
| Maximum finite-difference score error | `1.163025231676329e-11` |
| Maximum direct four-mode impulse residual | `1.3145040611561853e-13` |
| Checked calibrated impulse solves | 3,096,576 |

The posterior odds derivative lies in \([2(1-c),2(1+c)]/\sigma^2\), establishing strict monotonicity and validity of the calibration bracket.

**No score-formula, bisection, sign, intervention-knot or arm-indexing defect was detected.**

#### Extended full-DEV RK45 check

I extended independent integration to all 16,384 sources at both primary amplitudes. This revealed finite-step sensitivity missed by the random sample.

| Condition | 64-step mask differences | 128-step mask differences |
|---|---:|---:|
| Coupled calibrated | 1 | 0 |
| Coupled raw | 7 | 3 |
| Decoupled calibrated | 5 | 1 |
| Decoupled raw | 2 | 2 |
| **Total** | **15** | **6** |

Each condition contains 32,768 source-amplitude masks. Every disputed mask differed in one decision bit. A tighter RK45 replay with tolerances `1e-12/1e-14` confirmed the discrepancies.

For the primary coupled calibrated experiment:

- **D(0.5) and D(3) remain exactly unchanged.**
- **W remains exactly 0/16,384.**
- Source `6691` changes one isolated early-positive decision at high amplitude.
- Source `2709` changes one separable contrast at high amplitude.
- The RK45 interaction gap is **5.474853515625 pp**, differing from the registered 64-step estimate by one source, or **0.006103515625 pp**.

The registered +5.46875 pp interaction is correctly calculated for the specified numerical solver. Its approximate +5.47 pp magnitude survives higher-accuracy integration.

This distinction precludes a blanket claim that every stored decision is numerically exact. It does not alter B4.4 or the scientific disposition.

### 3.4 Raw-state coupling and Bayesian controls

#### Raw-state reversal counts

| Condition | D(0.5), pp | D(3), pp | Registered W | RK45 W |
|---|---:|---:|---:|---:|
| Coupled calibrated | +7.2876 | +47.4670 | 0 | 0 |
| Coupled raw | −4.6082 | −73.9502 | 417 | 417 |
| Decoupled calibrated | +5.8716 | +43.8660 | 0 | 0 |
| Decoupled raw | +6.5796 | −95.2332 | 1,078 | **1,079** |

The raw coupled low-amplitude sign is explained directly by the direction counts.

| Condition at d=0.5 | Positive | Negative | Net |
|---|---:|---:|---:|
| Coupled raw | 417 | 1,172 | −755 |
| Decoupled raw | 1,078 | 0 | +1,078 |

The coupled negative contribution concentrates in the \(H=-1\) subgroup, with 135 positive versus 1,025 negative decisions. The \(H=+1\) subgroup contributes 282 positive versus 147 negative.

Coupling changes the conditional mode spacing and posterior sensitivity. Equal raw displacement consequently delivers state-dependent evidence. At 0.5, the mean absolute coupled early and late evidence increments are approximately 0.836 and 4.632 log-odds units. In the decoupled model they are exactly 1 and 6.25.

The additional RK45 decoupled-raw reversal is source `388`. Independent one-dimensional inverse-CDF transport confirms its positive low-amplitude PM decision. Both saved midpoint resolutions miss that decision.

Thus **417 versus 1,078** correctly describes the registered computation. The higher-accuracy comparison is **417 versus 1,079**.

#### Exact Bayesian fusion

Opposite likelihood messages sum to zero. Independent sequential floating-point addition and direct posterior reconstruction yielded **0/16,384 order changes** at every grid amplitude.

**B4.7 — PASS.**

### 3.5 Registered gate verdict

| Gate | Independent result | Verdict |
|---|---|---|
| B4.1 | D(0.5) lower bound +6.469 pp | PASS |
| B4.2 | D(3) upper bound +49.031 pp | **FAIL** |
| B4.3 | W lower bound 0% | **FAIL** |
| B4.4 | Interaction lower bound +4.515 pp | PASS |
| B4.5 | FNR interval [−74.728, −65.723] pp | PASS |
| B4.6 | 1D calibrated reversal absent analytically and numerically | PASS |
| B4.7 | Zero Bayesian order changes | PASS |
| B4.8 | Both primary D convergence intervals [0,0] | PASS |

B4.8 applies to the aggregate primary decision contrast. It cannot guarantee convergence of every isolated trajectory, continuous logit or diagnostic condition.

The four-bit forward accounting and zero feedback are consistent with two ternary signs and public intervention times and amplitudes. Bisection and diagnostic trajectories incur additional computation.

**R9-P2 scientific disposition — KILL UPHELD.** The nonseparable interaction is genuine. Calibrated primacy strengthens at high amplitude, and the required within-instance reversal never appears in DEV.

---

## 4. Sixteen-holdout integrity

Inspected `DATASETS.csv`, `QUEUE.json`, both `guard.py` implementations, both guard logs, experiment entry points, file-loading code and run records.

The dataset registry contains exactly 16 locked confirmation entries.

| # | Locked holdout | Evidence of access |
|---:|---|---|
| 1 | CORD-V2-TEST100 | None |
| 2 | FUNSD-TE50 | None |
| 3 | FSDD-HOLD-2SPK | None |
| 4 | CLINC150-CONFIRM-TEST | None |
| 5 | CLINC150-CONFIRM-TEST-V2 | None |
| 6 | BBH-SHUFF7-CONFIRM100 | None |
| 7 | BBH-ARITH2-CONFIRM100 | None |
| 8 | OSCD-RGB-CONFIRM10 | None |
| 9 | LEVIRCD256-CONFIRM2048 | None |
| 10 | CELEBA20K-CONFIRM2440 | None |
| 11 | CHARTQA-TBL-CONFIRM1508 | None |
| 12 | MIDD2014-Q-CONFIRM4 | None |
| 13 | OI-R6-CONFIRM128 | None |
| 14 | MIDD2006-CONFIRM5 | None |
| 15 | UCIHAR-CONFIRM9 | None |
| 16 | BFCL-V3-MT-BASE-CONFIRM80 | None |

### Guard evidence

| Check | R9-P1 | R9-P2 |
|---|---|---|
| Guard imported first by scientific entry points | Yes | Yes |
| Registered holdout labels matched | 16/16 | 16/16 |
| Recorded violations | 0 | 0 |
| Recorded process entries | 7 | 9 |
| External benchmark inputs | Isolated BFCL DEV manifest and JSONL | None |

P2 recorded 9,390 audited events across its nine runs.

The P1 guard explicitly blocks the locked BFCL file and both combined raw filenames. Its Stage C allowlist permits only the isolated DEV manifest and JSONL. Source inspection found no alternative BFCL input path.

**This independent audit opened none of the locked holdouts or combined raw BFCL files.**

### Qualification of the zero-access certificate

Three coverage limits remain relevant.

- Python audit hooks cover importing processes and supported audit events. They do not constitute an immutable operating-system access history.
- P1 records process entries by basename, allowing repeated executions to replace earlier per-process details.
- P2's `BFCL` pattern covers the expected dataset directory and primary raw filename. The standalone basename `possible_answer_multi_turn_base.json` would escape that pattern outside a BFCL-labelled directory. P2 contains no data-loading path for this file.

These are auditability limitations. No evidence of actual contamination was found.

**Integrity verdict — PASS within the reviewed source and recorded execution boundary. Zero of sixteen holdouts have evidenced opens.** An unconditional historical certificate would require additional independent access telemetry.

---

## 5. Final scientific decision

| Decision | Verdict |
|---|---|
| Numerical reproduction | **PASS** |
| R9-P1 | **KILL UPHELD** |
| R9-P2 | **KILL UPHELD** |
| Registered gate mismatches | **0/15** |
| Evidenced locked confirmation opens | **0/16** |
| Confirmation authorization | **BLOCKED** |

R9-P1 establishes a substantial execution-information advantage but loses to the strongest registered execution-aware checksum.

R9-P2 establishes a measurable nonseparable interaction but fails both calibrated recency and within-instance reversal. Independent higher-accuracy integration strengthens confidence in that conclusion.

**Neither experiment satisfies its preregistered conjunction. No confirmation holdout should be opened.**

*Audit delivered through Markdown stdout. No repository files were modified by this audit.*