# R18-AUDIT · Independent hostile audit

**Final ruling — UPHOLD `KILL_STOP`**

**Round 18 closes with 0 survivors.** Blind-1 fails S2, S3, S4 and S5 independently. It also fails S6 under the adversarial review’s 64-pair specification.

The reported results reproduce exactly. More importantly, the independent forensic analysis establishes a mathematical limitation substantially stronger than the original negative result.

> Even an oracle allowed to restore any subset of all 896 eligible blocks losslessly cannot achieve less than **2.483462 m** aggregate bottleneck MAE on these six protected-endpoint evaluations. DCT-2D achieves **0.881113 m** within the actual communication budget.

The oracle remains **2.819× worse than DCT-2D**.

---

## 1. Audit integrity and coverage

I used the specified frozen Python 3.10.12 runtime, with independent in-memory verification implementations. I loaded the existing compiled evaluator without running the pilot entry point or its file-writing initialization.

| Audit item | Independently verified result |
|---|---:|
| CSV rows | 948 |
| Scored rows | 930 |
| Infeasible rows | 18 |
| Duplicate row identities | 0 |
| Nonfinite scored metrics | 0 |
| Missing required scored fields | 0 |
| Receiver endpoints | 256 |
| Eligible receiver pairs per tile | 26,364 |
| Sender pairs, seeds A / B | 1,611 / 1,672 |
| Reconstructed scored source streams | 930/930 |
| Source, wire and decoded hash matches | 930/930 |
| Independent RS two-erasure recoveries | 41,850/41,850 |
| Independent Dijkstra comparisons | 6,252 |
| Dijkstra maximum absolute difference | **0 m** |
| Authorized terrain files accessed | 6/6 |
| Locked confirmation datasets accessed | **0/17** |
| Repository writes or Git operations | **0** |

All six compressed-file hashes, crop hashes, crop dimensions, elevation extrema, void checks, manifest hash, and recorded C/Python/CSV hashes passed.

The forensic diagnostics consumed approximately **43 CPU-seconds**, including supplementary oracle verification and the optional lower-rate diagnostic. The separate codec and metric replay was conducted independently of that diagnostic budget.

---

## 2. Exact CSV-to-summary replay

I independently grouped rows by scope, arm, tile and replicate, averaged replicates within tile, and then assigned equal weight to each of the six tiles.

### 2.1 Recomputed results

All MAEs are in metres. Gain is \(1-L_{\mathrm{Topo-CF}}/L_C\), using the protected evaluation.

| Arm | Protected MAE | Unrestricted MAE | Gain |
|---|---:|---:|---:|
| Base-Only | 2.673659 | 2.673659 | +0.929% |
| SSE-Rank | 2.661805 | 2.333447 | +0.487% |
| GradCurv-Rank | 2.672685 | 2.400110 | +0.892% |
| Topo-Heuristic | 2.604145 | 2.273188 | −1.716% |
| **Topo-CF** | **2.648833** | **2.628705** | 0.000% |
| Topo-CF-B | 2.654036 | 2.633155 | +0.196% |
| Topo-CF-64pairs | 2.671092 | 2.568635 | +0.833% |
| Topo-CF-64pairs-B | 2.658221 | 2.549404 | +0.353% |
| Topo-Greedy | 2.648833 | 2.628705 | 0.000% |
| Matched-Perm | 2.669477 | 2.551506 | +0.773% |
| Random-45 | 2.666970 | 2.561192 | +0.680% |
| Pred-Lossless | Infeasible | Infeasible | — |
| Pred-NearLossless | 3/6 fit | 3/6 fit | — |
| Haar-2D | 2.679866 | 2.679866 | +1.158% |
| **DCT-2D** | **0.881113** | **0.881113** | **−200.623%** |
| Direct-MST-Tree | 5.297198 | 5.297198 | +49.996% |
| Adaptive-BestClassical | 0.881113 | 0.881113 | −200.623% |

### 2.2 Exact numerical agreement

| Recomputed JSON quantity | Comparisons | `max_abs_diff` |
|---|---:|---:|
| `tile_mae_m` | 186 | **0.0** |
| `mae_m` | 30 | **0.0** |
| `improvement_vs_primary` | 15 | **0.0** |
| `probe_gains` | 8 | **0.0** |
| `R_perm` | 1 | **0.0** |
| `transfer_gain` | 1 | **0.0** |
| `unrestricted_gain` | 1 | **0.0** |
| `seed_sign_change` | 4 Boolean values | **0 mismatches** |

**Overall numerical `max_abs_diff = 0.0`.**

The corresponding Markdown aggregate, protected per-tile and predictive-screening tables also reproduce at their displayed precision.

The exact independently recomputed diagnostics are

```text
R_perm             = -0.5913742690058867
transfer_gain      = -0.0059917288091437815
unrestricted_gain  = -0.12653272430739548
gain_vs_SSE        =  0.004873472586716665
gain_vs_matched    =  0.007733231344511982
```

Topo-CF strictly improves on SSE-Rank only on `N39W106`, `N44W111` and `N46E008`.

All seven scored distortion and failure metrics were independently checked against reconstructed decoded objects. No discrepancies were found.

---

## 3. Evaluator, leakage and communication audit

### 3.1 `merge_tree_fast.c` — PASS

The implementation correctly performs vertex-ordered Kruskal connectivity on the nonwrapping four-neighbor grid.

When vertex \(p\) activates, every previously activated neighbor \(q\) satisfies

\[
w(p,q)=\max(Z_p,Z_q)=Z_p.
\]

The stable row-major tie convention exposes every equal-height edge exactly once. Union-find records the first height at which terminal components become connected.

Consequently, the reported merge height is exactly

\[
h_Z(u,v)=\min_{\pi:u\leadsto v}\max_{p\in\pi}Z_p.
\]

I independently implemented heap-based minimax Dijkstra and checked five source endpoints per tile, including the original four reference sources.

| Tile | Comparisons | Maximum difference |
|---|---:|---:|
| N39W106 | 1,042 | 0 m |
| N38W107 | 1,042 | 0 m |
| N44W111 | 1,042 | 0 m |
| N46E008 | 1,042 | 0 m |
| N36W112 | 1,042 | 0 m |
| N35E139 | 1,042 | 0 m |
| **Total** | **6,252** | **0 m** |

I also verified the recorded fine-grid MST answers and independently constructed the coarse MST using SciPy. Independent parent-chain traversal reproduced the decoded tree queries.

### 3.2 Receiver-query leakage — PASS

The inspected encoder data flow satisfies the frozen information restrictions.

- Seed 1801 independently produces the protected partition and receiver endpoints.
- Both sender-probe sets exclude all protected blocks.
- Topo-CF and Topo-Greedy use sender-probe losses exclusively.
- Matched-Perm preserves the joint residual-energy and gradient quartile strata.
- Adaptive-BestClassical chooses its mode using sender seed A.
- Receiver endpoints enter reference evaluation and subsequent scoring.

I reconstructed the encoder selections without supplying receiver queries and reproduced the recorded serialized hashes.

**No receiver-query leakage was detected.** The public deterministic seed makes the receiver identities theoretically reconstructible, but the inspected encoder paths do not reconstruct or use them.

### 3.3 Serialization and RS(10,8) — PASS

I independently constructed a GF(256) Vandermonde generator and inverted every eight-row decoding matrix, providing an alternative implementation to the pilot’s Lagrange interpolation.

Every scored stream passed all 45 possible two-packet erasure patterns.

| Component | Bytes |
|---|---:|
| Explicit source header | 64 |
| Quantized base | 5,120 |
| 45 block indices | 90 |
| 45 residual blocks | 2,880 |
| Padding | 38 |
| **Source** | **8,192** |
| Ten RS packet payloads | 10,240 |
| Ten transport headers | 80 |
| **Wire** | **10,320** |

The independent replay verified serialized CRC32 fields, byte equality, source SHA-256, wire SHA-256 and decoded-object SHA-256.

There were **zero recovery failures in 41,850 trials**.

### 3.4 Classical competitors

I independently reproduced all tested predictive and transform coding sizes, including unsuccessful quantizer attempts before the first feasible stream.

| Tile | Best lossless B | Best near-lossless B | Feasible near-lossless MAE |
|---|---:|---:|---:|
| N39W106 | 23,056 | 9,764 | — |
| N38W107 | 22,582 | 8,996 | — |
| N44W111 | 17,132 | 7,684 | 2.823661 |
| N46E008 | 35,844 | 12,896 | — |
| N36W112 | 14,576 | 7,751 | 1.421901 |
| N35E139 | 23,148 | 7,874 | 4.494690 |

The 18 infeasible rows correctly comprise 12 lossless and six near-lossless tile/scope rows. They carry no fabricated distortion scores.

The direct-tree representation also fits exactly, including its header, parent directions, quantized edge heights and partial endpoint correction representation.

---

## 4. DCT-2D forensic reconstruction

**DCT-2D is a genuine serialized competitor. Its victory survives independent reconstruction.**

The codec uses an orthonormal DCT-II of the minimum-offset raster, integer quantization, zigzag-coded coefficient byte planes, entropy compression and a paid header. LZMA won the entropy comparison on all six tiles.

I rebuilt the source streams, transported and recovered them, and reconstructed the inverse transforms from the serialized fields and entropy payload.

| Tile | Step \(q\) | Raw B¹ | Elevation RMSE | Bottleneck MAE | Bottleneck p99 |
|---|---:|---:|---:|---:|---:|
| N39W106 | 5 | 7,700 | 1.024875 | 0.777689 | 3 m |
| N38W107 | 5 | 7,080 | 1.014490 | 0.728873 | 2 m |
| N44W111 | 3 | 8,132 | 0.694950 | 0.434304 | 2 m |
| N46E008 | 14 | 8,056 | 3.031318 | 2.267069 | 9 m |
| N36W112 | 3 | 5,212 | 0.624292 | 0.318009 | 2 m |
| N35E139 | 5 | 8,024 | 1.049939 | 0.760734 | 3 m |
| **Equal-tile mean** | | | | **0.881113** | |

¹ Includes the 64-byte header before padding. Every stream was padded to 8,192 source bytes and transported in 10,320 wire bytes.

The exact reconstructed aggregate is

\[
\boxed{L_{\mathrm{DCT}}=0.8811131340717139\ \mathrm m}
\]

DCT beats Topo-CF on **6/6 tiles**. Adaptive-BestClassical independently selects DCT on every tile using sender information.

---

## 5. Diagnostic A — Why Greedy and CF have identical MAE

**Finding — no Greedy implementation bug detected.**

I independently recalculated all 1,024 single-block counterfactual scores per tile and replayed sequential Greedy selection, including the refreshed leading 64 candidates at each subsequent step.

### Protected evaluation

| Tile | Positive CF scores | Zero CF scores | Negative CF scores | Shared selected blocks | Different receiver answers |
|---|---:|---:|---:|---:|---:|
| N39W106 | 49 | 847 | 0 | 45/45 | 0 |
| N38W107 | 49 | 847 | 0 | 45/45 | 0 |
| N44W111 | 37 | 858 | 1 | 45/45 | 0 |
| N46E008 | 56 | 840 | 0 | 45/45 | 0 |
| N36W112 | 25 | 871 | 0 | 45/45 | 0 |
| N35E139 | 40 | 856 | 0 | **44/45** | **0** |

Across all protected candidates, **5,119 of 5,376 blocks (95.22%)** have zero net single-block CF score.

Greedy genuinely changes selection order on four protected tiles. Its marginal scores also change during sequential rescoring, establishing that interactions exist.

The decisive exception is `N35E139`.

| Diagnostic | Topo-CF | Topo-Greedy |
|---|---:|---:|
| Differing selected block | 751 | 270 |
| Sender summed absolute error | 130 | 76 |
| Receiver MAE | 1.598088 | 1.598088 |
| Decoded raster | Distinct | Distinct |

Greedy reduces sender-probe error by **41.54%** relative to CF on this tile, yet changes none of the 26,364 receiver answers.

For the unrestricted evaluation, all six selected sets coincide.

**Causal interpretation.** Greedy rescoring is operational. Five protected tiles retain the same final block set, while the one genuinely improved sender solution fails to transfer to receiver queries. Sparse sender influence and poor transfer explain the identical receiver metrics.

---

## 6. Diagnostic B — Exact protected-endpoint floor

This is the strongest independent finding of the audit.

### 6.1 Restoring all 896 eligible blocks

I reconstructed the registered base, retained its values in all 128 protected blocks, and replaced every eligible pixel with exact ground truth.

The largest observed base residual is 89 m, so the registered signed residual representation can express all six tiles’ corrections exactly without clipping.

| Tile | Base MAE | All 896 restored | Base error remaining | DCT MAE |
|---|---:|---:|---:|---:|
| N39W106 | 2.757927 | 2.716014 | 98.48% | 0.777689 |
| N38W107 | 2.607267 | 2.526096 | 96.89% | 0.728873 |
| N44W111 | 1.018055 | 0.988090 | 97.06% | 0.434304 |
| N46E008 | 7.314823 | 6.416098 | 87.71% | 2.267069 |
| N36W112 | 0.745486 | 0.730618 | 98.01% | 0.318009 |
| N35E139 | 1.598392 | 1.523858 | 95.34% | 0.760734 |
| **Aggregate** | **2.673659** | **2.483462** | **92.8863%** | **0.881113** |

### 6.2 Independent proof of optimality over every subset

An important mathematical qualification is necessary. Restoring every eligible block does **not automatically establish** the best possible subset. Absolute bottleneck errors can increase after a correction because distinct elevation errors can compensate for one another.

I therefore independently proved the optimum for these six instances.

Let \(B\) denote the base, and \(F\) the fully restored eligible raster. Every permitted subset reconstruction \(Y\) satisfies

\[
Z^-=\min(B,F)\leq Y\leq\max(B,F)=Z^+.
\]

Monotonicity of minimax path height gives

\[
h_{Z^-}(u,v)\leq h_Y(u,v)\leq h_{Z^+}(u,v).
\]

A rigorous per-query error lower bound follows:

\[
\ell_{uv}=
\max\left\{
h_{Z^-}-h_X,\;
h_X-h_{Z^+},\;
0
\right\}.
\]

The initial aggregate lower bound is **2.481180 m**, already sufficient to establish the impossibility of beating DCT.

I tightened the bound by branching on whole-block choices and recomputing the lower and upper envelopes. I cross-checked the resulting certificates through independently constructed SciPy grid MSTs.

For reproducibility, the following smaller exhaustive certificate suffices. Block indices are zero-based. Enumerate all binary assignments on the listed blocks, leaving the remaining eligible blocks bounded by their pixelwise envelopes.

| Tile | Certificate block indices | Assignments | Minimum bounded error sum |
|---|---|---:|---:|
| N39W106 | 667, 799, 880, 881, 913 | 32 | 71,605 |
| N38W107 | 1010 | 2 | 66,598 |
| N44W111 | 272, 1007, 1008 | 8 | 26,050 |
| N46E008 | 7, 8 | 4 | 169,154 |
| N36W112 | 147, 148, 180 | 8 | 19,262 |
| N35E139 | 358, 389, 390, 461, 518, 534 | 64 | 40,175 |

Every tile's minimum lower bound equals the attainable all-restored error sum. These 118 assignments collectively certify all subset possibilities on their respective tiles.

The exact optimum is therefore

\[
\boxed{
\min_{\text{eligible block subsets}}
L
=
\frac{392844}{158184}
=
2.4834622970717644\ \mathrm m
}
\]

### 6.3 Error decomposition

| Quantity | MAE |
|---|---:|
| Original Base-Only | 2.673659 m |
| Actual Topo-CF | 2.648833 m |
| Exact unrestricted-budget protected oracle | 2.483462 m |
| Maximum possible improvement over base | 0.190196 m |
| Actual CF improvement over base | 0.024826 m |
| DCT-2D | 0.881113 m |

The decomposition establishes three distinct facts.

- **92.8863%** of aggregate base error is strictly irreducible by the permitted eligible-block corrections.
- Topo-CF captures **13.05%** of the improvement available between the base and the unlimited-patch oracle.
- Even perfect selection with unlimited eligible patches leaves **2.819×** DCT’s error.

A simpler lower bound using only overestimated protected endpoint elevations gives **1.109335 m**. That bound alone exceeds DCT’s aggregate MAE.

Additionally, **92.93% of receiver pairs** have identical lower- and upper-envelope bottleneck heights. Their answers are invariant to every admissible subset correction.

This establishes a structural failure of the protected coarse-base representation for these six evaluations.

---

## 7. Diagnostic C — Lower-rate sensitivity

I ran an additional in-memory **0.50 source-bpp** diagnostic in approximately 3.88 CPU-seconds.

The original 5,120-byte base cannot fit a 4,096-byte budget. I therefore used an explicitly exploratory 32×32 ten-bit base with 41 correction blocks for the heuristic, preserving the protected partition and receiver queries.

| Method | 1.00 bpp registered | 0.50 bpp exploratory |
|---|---:|---:|
| Base-Only | 2.673659 | 6.102659 |
| Topo-Heuristic | 2.604145 | 5.939197 |
| **DCT-2D** | **0.881113** | **1.313666** |

DCT wins all six half-rate comparisons. The half-rate results are source-codec diagnostics using serialized 4,096-byte buffers. They do not constitute an additional registered RS transport experiment.

### Mathematical explanation

For any two elevation fields,

\[
\boxed{
|h_X(u,v)-h_{\hat X}(u,v)|
\leq \|X-\hat X\|_\infty
}
\]

because every path maximum changes by at most the maximum pixel error. Taking minima over paths preserves that bound.

The uniform norm provides this pointwise guarantee. Elevation RMSE alone does not provide the same guarantee.

DCT’s strong result is consistent with globally accurate reconstruction preserving bottleneck heights across the raster, including the receiver endpoints.

---

## 8. Firewall and resource accounting

### Dataset isolation

`DATASETS.csv` contains exactly 17 entries labeled `locked_confirm_holdout`. The AWS DEV6 registration is separate, identifies the six authorized geographic tiles, and matches the manifest hash prefix.

The pilot allowlist restricts terrain data access to the six named files. The recorded execution reports zero terrain-run firewall events.

I independently restricted terrain reads to those same six paths.

**Audit finding — 0/17 locked confirmation datasets accessed.**

The historical ledger records 12 denied metadata checks during an initial import preflight. These are disclosed in the report and do not establish successful protected-data access. Historical execution cannot be given an absolute operating-system-level attestation from application logs alone.

### CPU accounting

| Accounting point | CPU seconds |
|---|---:|
| Pilot summary aggregation | 89.612268 |
| Through original CSV audit | 89.940367 |
| Complete recorded ledger | **89.961405** |
| Authorized ceiling | 900 |

The phase totals satisfy their respective caps. Three Random-45 runtime entries are zero at the recorded clock resolution, as disclosed.

The recorded GPU usage is 0.00 GPU-minutes. No GPU execution was required for this independent audit.

---

## 9. Final S1–S6 adjudication

| Gate | Ruling | Independent evidence |
|---|---|---|
| **S1 Accounting** | **PASS** | 930 reconstructed streams, exact source/wire sizes, 41,850 successful erasure recoveries, no detected leakage |
| **S2 Classical bypass** | **STOP** | DCT and adaptive classical achieve 0.881113 m against 2.648833 m, winning 6/6 |
| **S3 Insufficient effect** | **STOP** | +0.4873% over SSE, 3/6 wins. Both requirements fail |
| **S4 Mechanism failure** | **STOP** | \(R_{\rm perm}=-0.591374\), but gain over matched permutation is only +0.7733% |
| **S5 Transfer and unrestricted** | **STOP** | Transfer −0.5992%, unrestricted −12.6533%. Both fail |
| **S6 Compute and stability** | **STOP** | Compute and evaluator pass. The review’s 64-pair sender gain changes sign |

### S6 specification sensitivity

| Sender configuration | Seed 1811 gain | Seed 1812 gain | Sign change |
|---|---:|---:|---|
| Protected, all eligible pairs | +0.4873% | +0.2919% | No |
| Protected, 64 pairs | −0.3489% | +0.1347% | **Yes** |
| Unrestricted, all eligible pairs | −12.6533% | −12.8440% | No |
| Unrestricted, 64 pairs | −10.0790% | −9.2549% | No |

The original pilot correctly distinguishes the two sender specifications. S6 passes under the protected all-pairs interpretation alone and stops under the review’s 64-pair requirement.

This distinction cannot alter the final verdict.

---

## 10. Final independent judgment

```text
AUDIT_ID:                  R18-AUDIT
PILOT_ID:                  R18-P1-PILOT
CSV_REPLAY_MAX_ABS_DIFF:   0.0
DIJKSTRA_MAX_ABS_DIFF:     0.0 m
BITSTREAM_HASH_MISMATCHES: 0
RS_RECOVERY_FAILURES:      0 / 41850
LOCKED_HOLDOUT_ACCESS:     0 / 17

S1: PASS
S2: STOP
S3: STOP
S4: STOP
S5: STOP
S6: STOP

EXACT_PROTECTED_ORACLE:    2.483462297072 m
DCT_2D:                    0.881113134072 m
IRREDUCIBLE_BASE_ERROR:    92.88629324%

PILOT_VERDICT:             KILL_STOP
INDEPENDENT_RULING:        UPHOLD KILL_STOP
ROUND_18_SURVIVORS:        0
```

The experiment is a valid negative result. The strongest failure is the independently certified protected-endpoint floor, which precludes competitiveness with DCT even after eliminating the eligible patch-count constraint entirely.

**Close Round 18. No advancement, confirmation evaluation or additional experimental allocation is justified by this pilot.**

All audit results are delivered here. No repository or experiment files were modified.