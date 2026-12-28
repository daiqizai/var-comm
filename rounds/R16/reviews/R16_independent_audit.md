# R16-AUDIT — Independent scientific adjudication

**Both KILL verdicts are upheld. Confirmation authorization is DENIED.**

The independent recomputation reproduced the reported numerical results. The adversarial audit also found a stronger, decoder-valid classical baseline that reverses C2’s nominal advantage.

| Challenge | Audited gates passed | Audited verdict | Confirmation |
|---|---:|---|---|
| R16-C1 | 3/7 | **UPHOLD KILL** | DENIED |
| R16-C2 | 3/7 | **UPHOLD KILL** | DENIED |

All computations used the specified `frozen_visual_py310/bin/python` runtime, Python 3.10.12 and NumPy 2.2.6. Native kernels were compiled into anonymous memory. No repository files were written, no Git operations were performed, and no unrelated tests were executed.

## 1. Firewall and provenance

| Verification | C1 | C2 |
|---|---:|---:|
| Recorded `firewall_events` | 0 | 0 |
| Independent successful replay firewall events | 0 | 0 |
| Locked confirmation holdouts opened during audit | 0/17 | 0/17 |
| Unauthorized dataset accesses observed | 0 | 0 |
| Frozen model/table digest match | PASS | PASS |
| Runner source hash match | PASS | PASS |

I checked the 17 locked entries in `DATASETS.csv`, covering CORD, FUNSD, FSDD, both CLINC partitions, both BBH partitions, OSCD, LEVIR, CelebA, ChartQA, both Middlebury partitions, OpenImages, UCI-HAR, BFCL and Gowalla.

Specifically, the replay opened none of the following.

- `UCIHAR-CONFIRM9` or `UCI HAR Dataset/test`
- `GOWALLA-R15-CONFIRM128`
- `loc-gowalla_totalCheckins.txt.gz`
- `gowalla_r15_dev96.npz`
- Any other sealed confirmation dataset

C1 accessed only its authorized WISDM and HAR train inputs. C2 accessed CAL32, PROSP96 and the 18 authorized WISDM development subjects, alongside permitted manifests and reference sources.

**Evidence limitation.** The historical summaries and logs record zero events, corroborated by source inspection and instrumented replay. They cannot establish an exhaustive historical process-wide access record. C2’s original hook also intercepts `open` without C1’s explicit `stat`/`lstat` wrappers.

An initial audit invocation reached C2’s ordinary summary-output operation. My independent write guard rejected it before any write occurred. The completed replay excluded output routines entirely.

---

# Part A — R16-C1

## 2. Independent CSV and bootstrap recomputation

I reconstructed all 1,320 subject-method observations, covering 22 codecs and three domains. I recomputed every mean, individual comparison, family comparison, favorable count and paired interval using 20,000 whole-subject resamples with seed `160404`.

The independent implementation used direct indexed floating-point losses and selected the strongest aggregate family member separately inside each replicate.

### Numerical reconciliation

| Quantity | Exact `max_abs_diff` |
|---|---:|
| Replayed CSV losses and error counts | 0 |
| Replayed stream hashes and other non-timing fields | 0 mismatches |
| JSON mean error rates, percentage points | `3.552713678800501e-15` |
| JSON absolute gains and CI endpoints | `5.551115123125783e-17` |
| JSON relative gains and CI endpoints, % | `4.547473508864641e-13` |
| JSON wins, ties and aggregate counts | 0 |
| REPORT mean error rates, pp | `4.875742046550613e-06` |
| REPORT absolute gains and CI endpoints, pp | `4.9366696968089485e-05` |
| REPORT relative gains and CI endpoints, % | `0.0004978454725446113` |
| REPORT comparisons after displayed rounding | **0** |
| CSV-derived timing medians, p95 and totals | **0** |

All 96 reported individual and family comparisons and their 192 paired intervals reconciled. The differences are consistent with floating-point arithmetic and displayed rounding.

### Primary results

Positive Δ and gain favor the challenger.

| Population | Strongest baseline | Challenger error | Baseline error | Δ pp [95% CI] | Gain % | Wins |
|---|---|---:|---:|---|---:|---:|
| WISDM | SC-JointRVQ | 8.67531% | 9.31599% | 0.6407 [0.4236, 0.8716] | 6.877 | 15/18 |
| HAR total | SC-4bit-Stride4-SQ | 2.42139% | 0.65005% | −1.7713 [−2.2297, −1.3993] | −272.495 | 1/21 |
| HAR body | DPCM-Rice | 3.98186% | 0.59746% | −3.3844 [−3.9295, −2.8961] | −566.459 | 0/21 |

The WISDM result clears all registered G3 thresholds. Both HAR results fail decisively.

## 3. G1, G2 and G4 — Replication, wire and causality

### Exact historical replication

I independently reconstructed the original 496-relay operator and the frozen float64 Lloyd codebook, then performed a separate exhaustive block search using packed integer relay states.

| Measurement | Independent result |
|---|---:|
| Eligible TRAIN / CAL / DEV | 22 / 9 / 18 |
| Relay outputs | 18,284,544 |
| Stateful errors | 1,586,240 |
| ThresholdLocal errors | 2,074,234 |
| Stateful error rate | 8.675305219534049% |
| ThresholdLocal error rate | 11.344193215865814% |
| Stateful deviation from registered reference | +0.00030522 pp |
| ThresholdLocal deviation | +0.00019322 pp |
| Historical ThresholdLocal subject error matches | 18/18 |
| Historical ThresholdLocal bitstring hash matches | 18/18 |

Both deviations fall comfortably inside ±0.005 pp. The original and replay freeze digests also reconciled.

**G1 — PASS.**

### Wire and release delay

Independent replay verified all 2,458 streams, including calibration and controls.

- Exactly 2,048 bits per subject.
- Zero transport mismatches.
- Zero encoder/decoder relay-trace mismatches.
- All 1,320 exported evaluation stream hashes reproduced.

The experiment satisfies the explicit task’s 1-bit/sample contract. The adversarial review literally specifies 2,048 bits per 1,024 samples, which remains an unresolved registration conflict.

More importantly, strict sample causality fails independently of that conflict.

**Direct counterexample.** I changed only the eighth rank of the first calibration block.

| Measurement | Original | Perturbed |
|---|---|---|
| Input ranks | `[20,16,11,12,8,6,8,11]` | `[20,16,11,12,8,6,8,32]` |
| Selected VQ index | 44 | 207 |
| First reconstructed rank | 20 | 19 |

This changed **19 first-sample relay outputs**. The preceding seven source samples were identical.

| Causality condition | Result |
|---|---|
| No future-block dependence | PASS |
| No future-sample dependence | **FAIL** |
| Maximum algorithmic release delay | **7 samples** |
| WISDM initial buffering | 350 ms |
| HAR initial buffering | 140 ms |

**G2 — FAIL.**

### Zero-hysteresis identity

| Control | Independent result |
|---|---:|
| Index comparisons | 4,608 |
| Index mismatches | 0 |
| Decoded relay mismatches | 0 |
| Subject loss mismatches | 0 |
| Matched error counts | 1,685,247 / 1,685,247 |
| Zero-hysteresis gain | **0.000000%** |
| Restored hysteresis gain | **23.526468%** |

The identity control is exact. The restored comparison exceeds the required 15%.

**G4 — PASS.**

## 4. Competitor strength and HAR integrity

### Classical baseline inspection

I inspected the selection, state-update, calibration, packing and decoding paths in [run_r16_c1.py](experiments/R16-C1_stateful_vq_challenge/run_r16_c1.py).

| Competitor | Audit finding |
|---|---|
| SC-1bit-SQ | State-dependent two-representative partition with TRAIN transition weights |
| SC-2bit-Stride2-SQ | Four-representative dynamic programming and exact stride scoring |
| SC-4bit-Stride4-SQ | Sixteen-representative dynamic programming and exact stride scoring |
| SC-ClosedLoop-DPCM | Closed-loop decoded state, adaptive CAL-selected steps and instantaneous relay-loss selection |
| Subsampled-Relay-2048b | CAL selection across rank, boundary and snapshot variants |
| Direct-LossyRelay-RLE | Charged bounded event coding with CAL-selected threshold |
| SC-JointRVQ | Two TRAIN-fitted codebooks and exhaustive 256-pair stateful search |

I found no evidence of deliberately crippled mandatory competitors. The scalar policies optimize their specified conditional surrogate, which leaves room for stronger policies. The direct and scalar families already defeat the challenger on HAR.

### Family-specific necessity

| Domain | Best scalar/DPCM gain | Best causal-direct gain |
|---|---:|---:|
| WISDM | +28.660% | +58.091% |
| HAR total | −272.495% | −69.919% |
| HAR body | −300.937% | −147.612% |

Neither true zero-delay state-conditioned scalar method beats the challenger in aggregate. However, zero-delay Rank5-ZOH beats it on both HAR representations. The three-sample-delay SC-4bit-Stride4-SQ also beats it on both.

Consequently, excluding the long-delay historical DPCM-Rice comparator cannot rescue G5 or G7.

### HAR window reconstruction

Independent replay reproduced the authorized HAR input hashes, selected row indices and activities.

| Check | Result |
|---|---:|
| Authorized HAR train files | 8 |
| Participants | 21 |
| Selected distinct 128-sample windows | 336 |
| Distinct six-channel 64-sample halves | 672/672 |
| Duplicated selected half-windows | 0 |
| Verified internal two-row continuity links | 292/292 |
| HAR-fitted thresholds, codebooks or policies | 0 |

Participant 1 uses the disclosed four-segment fallback, with 512-sample resets. The other participants use the registered 1,024-sample framing.

I found no concatenation of overlapping selected windows or HAR-derived normalization. The fallback does depend on a known fixed stream schedule, which should remain explicit in any deployment claim.

### Subject-level diagnosis

The following Δ values compare against each domain’s observed strongest aggregate competitor.

| Domain | Most favorable subjects, Δ pp | Least favorable subjects, Δ pp |
|---|---|---|
| WISDM | 1644 +1.7910, 1642 +1.4496, 1650 +1.0246 | 1638 −0.1147, 1639 −0.1117, 1633 −0.0043 |
| HAR total | 15 +1.0559 | 3 −3.4947, 8 −3.1894, 6 −3.0311 |
| HAR body | 27 −1.3246 | 8 −5.8980, 15 −5.7430, 17 −4.8736 |

HAR’s lower temporal variation helps explain the transfer failure. For example, 87.5% of participant 8’s total-acceleration blocks and 81.64% of the body-acceleration blocks have constant threshold ranks. Scalar and held representations exploit this structure effectively.

This is a descriptive diagnosis. It does not establish causality or justify retuning.

## 5. Deployment timing

The original frozen encoder ceiling was **0.0734856 ms**. The surviving CAL timing CSV gives a tighter replay-derived ceiling of 0.0511176 ms.

| Domain | Encoder p95 ms | Frozen ceiling ms | Decoder p95 ms | Decoder limit ms |
|---|---:|---:|---:|---:|
| WISDM | 4.789990 | 0.073486 | 0.021662 | 0.032697 |
| HAR total | 4.864906 | 0.073486 | 0.015181 | 0.026894 |
| HAR body | 4.669086 | 0.073486 | 0.016164 | 0.034142 |

The decoder passes. The encoder exceeds its ceiling by approximately 64–66×.

The independent pinned-thread replay reproduced the same qualitative failure. The original experiment’s conservative reported CPU bound is 38.196 seconds against 120 seconds.

The interrupted first run and repeated CAL/WISDM timing are disclosed deviations. I verified the first freeze digest, although the original interrupted timing samples are unavailable for independent reconstruction.

## 6. Final C1 gates

| Gate | Audited decision | Reason |
|---|---|---|
| G1 | **PASS** | Exact historical reproduction and clean observed access |
| G2 | **FAIL** | Seven-sample buffering and literal rate conflict |
| G3 | **PASS** | 6.877% gain, 0.6407 pp, positive CI, 15/18 wins |
| G4 | **PASS** | Exact collapse and 23.526% restoration |
| G5 | **FAIL** | Both HAR representations lose |
| G6 | **FAIL** | Encoder substantially exceeds ceiling |
| G7 | **FAIL** | Both classical families defeat the challenger on HAR |

**R16-C1 — UPHOLD KILL.**

The reproducible scientific finding is the WISDM advantage of block-causal state-conditioned VQ. Strict sample-level zero-lookahead, transferable superiority and VQ-specific necessity remain unsupported.

---

# Part B — R16-C2

## 7. Independent CSV and bootstrap recomputation

I recomputed all 3,744 prospective rows and 468 WISDM subject-method rows, covering all 13 methods, nine Gowalla range/stratum combinations and two WISDM workloads.

The recomputation included the selected and exhaustive comparisons, all five beam-versus-family comparisons, matched-compute pools, replicate winner counts and both absolute and relative paired intervals.

### Numerical reconciliation

| Quantity | Exact `max_abs_diff` |
|---|---:|
| Replayed prospective and OOD CSV D/E values | **0** |
| JSON means and comparator means | `6.938893903907228e-18` |
| JSON absolute gains and CI endpoints | `1.3877787807814457e-17` |
| JSON relative gains and CI endpoints, % | `9.094947017729282e-13` |
| JSON wins and bootstrap winner counts | 0 |
| REPORT means | `4.9879308311288895e-08` |
| REPORT absolute gains and CI endpoints | `4.945543386923254e-08` |
| REPORT relative gains, % | `0.0048455604270847275` |
| REPORT comparisons after displayed rounding | **0** |

All 220 core comparisons and 55 additional beam-family comparisons reconciled, covering **550 paired confidence intervals**.

### Selected beam B=16 against strongest eligible classical family

| Population | RVQ D | Best classical D | Gain % | Δ [95% CI] | Wins |
|---|---:|---:|---:|---|---:|
| full/ALL | .0028573 | .0028766 | +0.67 | .0000193 [−.0008472, .0007034] | 64/96 |
| full/IN | .0024988 | .0026269 | +4.88 | .0001281 [−.0003746, .0004628] | 58/87 |
| full/TAIL | .0063226 | .0052906 | −19.51 | −.0010320 [−.0094234, .0050196] | 6/9 |
| extrap/ALL | .0028574 | .0028766 | +0.67 | .0000192 [−.0008473, .0007032] | 64/96 |
| extrap/IN | .0024989 | .0026269 | +4.87 | .0001279 [−.0003746, .0004627] | 58/87 |
| extrap/TAIL | .0063226 | .0052906 | −19.51 | −.0010320 [−.0094234, .0050196] | 6/9 |
| native/ALL | .0030759 | .0028508 | −7.89 | −.0002250 [−.0011006, .0003438] | 62/96 |
| native/IN | .0024757 | .0026254 | +5.70 | .0001497 [−.0003855, .0004731] | 59/87 |
| native/TAIL | .0088774 | .0050295 | −76.51 | −.0038479 [−.0108599, .0002375] | 3/9 |
| WISDM timestamp gap | .0259594 | .0012162 | −2034.51 | −.0247432 [−.0279033, −.0213099] | 0/18 |
| WISDM acceleration | .0137481 | .0012953 | −961.36 | −.0124527 [−.0167074, −.0085828] | 0/18 |

The tree is the observed winner in every population except timestamp gap, where TwoHalfMax wins.

The best-in-family bootstrap genuinely matters. On full/IN, the tree wins 13,254 replicates and C₀ wins 6,746. A fixed-tree bootstrap would implement a different statistical test.

## 8. G1 — Prospective integrity

I independently SHA-256 verified the authorized prospective NPZ.

```text
e1e4706d182b67576add8e54f086940185006b2cf06c627d305c17e5a430f576
```

The recalculated frozen tables digest also matched.

```text
39a48e700a105024f7c20b4478fed43583a88d097a90daafe8e58734ec3e8ed4
```

| Check | Result |
|---|---|
| Prospective IDs and manifest ordering | PASS |
| Registered ranks | 256–351 |
| CAL32 identity overlap | 0 |
| Historical DEV96 identity overlap | 0 |
| CONFIRM128 overlap recorded in manifest | 0 |
| Combined visible distinct IDs | 224 |
| Independently reconstructed ALL / IN / TAIL | 96 / 87 / 9 |
| CAL-only table fitting and selection | PASS |
| Frozen tables unchanged through evaluation | PASS |

**Important qualification.** CONFIRM128 identities are sealed and represented by a commitment hash. Their direct intersection cannot be independently recomputed without violating the firewall. The same restriction prevents reconstructing the complete 11,293-user ranking from raw Gowalla.

I accept the registered disjointness certificate for G1, supported by the visible identity, ordering and data-hash checks.

**G1 — PASS, with the above provenance limitation.**

## 9. G2 — Wire, SQLite and block independence

I replayed all registered codecs using the authorized datasets and real in-memory SQLite execution.

| Check | Independent result |
|---|---:|
| Payload bits per 16-gap block | 64 |
| Header bits per block | 64 |
| Total wire bits per block | 128 |
| Deployable blocks checked, including CAL/OOD | 43,776 |
| Round-trip mismatches | 0 |
| Round-trip maximum absolute discrepancy | 0.0 |
| Permuted memoryless blocks checked | 40,128 |
| Permutation discrepancies | 0 |
| Permutation maximum absolute discrepancy | 0.0 |
| Prospective SQL intervals | 792,576 |
| Prospective decoded SQLite maxima checked | 30,910,464 |
| Total decoded SQLite maxima checked | 48,148,992 |
| SQL interval-index or maximum discrepancies | 0 |
| SQLite maximum absolute discrepancy | 0.0 |

The interval reconciliation is exact.

\[
8(136)+7,168=8,256,\qquad 96(8,256)=792,576.
\]

The decoder reconstructs allocations, topology and indices from the charged payload and frozen tables. C₀ is correctly distinguished as the history-dependent encoder. The remaining memoryless codecs pass reordered re-encoding and independent decoding.

**G2 — PASS.**

## 10. G5 — Exact search and multiplicity mechanism

I independently enumerated the complete 65,536-pair RVQ reconstruction set for every prospective four-gap subvector under all three range conditions. I also independently reconstructed multiplicity weights by explicit within-block interval enumeration.

| Range | Subvectors | Exact vs greedy violations | B=256 vs independently enumerated optimum, max diff | Strict improvements over greedy |
|---|---:|---:|---:|---:|
| Full | 3,072 | 0 | 0.0 | 2,044 |
| Extrapolated | 3,072 | 0 | 0.0 | 2,061 |
| Native | 3,072 | 0 | 0.0 | 2,059 |

Across CAL, prospective and OOD panels, all 14,592 tested subvectors satisfy monotonicity.

The actual execution-loss improvements also survive.

| Comparison | Gain | Δ [95% CI] | Wins |
|---|---:|---|---:|
| B=16 vs greedy, ALL | 54.738% | .0034555 [.0021810, .0048645] | 79/96 |
| Weighted vs unweighted, ALL | 70.418% | .0068016 [.0055172, .0080101] | 92/96 |
| Weighted vs unweighted, IN | 73.697% | .0070013 [.0059992, .0080583] | 84/87 |

These are genuine improvements within the frozen RVQ architecture.

**G5 — PASS.**

## 11. Competitor and tail-confounder audit

### Registered baseline implementations

| Baseline | Independent finding |
|---|---|
| FullTail-CartesianTree-64-Opt | Exact 26-bit Catalan topology, 38 value bits, ten CAL-tested profiles, parent-bounded reconstruction |
| OptScalarAlloc-64 | Charged four-bit profile and 60 scalar bits, 16 DP-trained profiles, decoder-valid selection |
| SQ4-MaxOpt-FullTail | CAL-weighted scalar-grid optimization with reserved endpoints |
| C₀-FullTail | 240 candidates, charged refinement positions, causal historical maximum correction |
| Local-240-FullTail | Same candidate family with block-local selection |
| TwoHalfMax | Charged peak positions and refinements in both half-blocks |
| Oracle-Alloc-64 | Uncharged allocation diagnostic, correctly excluded from eligibility |

I found no hidden allocation channel or missing topology charge.

The registered allocator is exact within its trained profile representation and surrogate. It does not establish global optimality among all possible decoder-valid scalar allocation schemes.

### Upper-support qualification

The registered full and extrapolated endpoints are present. Independent synthetic endpoint probes confirmed isolated high peaks can reach 32.0 and 25.8 through every deployable method.

However, equivalent endpoint availability does not imply equivalent ability to represent sustained extreme values.

For a synthetic 128-value all-maximum stream under full support:

| Method | Values reproduced exactly at 32 |
|---|---:|
| SQ4 | 128/128 |
| OptScalarAlloc | 128/128 |
| RVQ beams | 128/128 |
| Cartesian tree | 56/128 |
| C₀ | 16/128 |
| Local-240 | 16/128 |
| TwoHalfMax | 16/128 |

The tree’s unallocated nodes use a fixed median reconstruction. The refinement codecs retain coarse unrefined values below the physical endpoint.

These are real representational limitations. I would reject a claim of identical dense-tail support across all methods, although the registered reserved-upper-endpoint requirement is satisfied.

### Tail influence

The nominal ALL advantage is fragile.

- Full-range IN improvement is only 4.875%, below 5%.
- Extrapolated IN improvement is 4.870%, also below 5%.
- Both confidence intervals cross zero.
- Full-range TAIL loss is 19.505% worse despite six favorable users.
- User rank 301 contributes an individual Δ of approximately −0.031152, illustrating the influence of large adverse cases.

The native condition’s 5.70% IN point estimate cannot rescue G4 because its interval crosses zero and it is the diagnostic range.

**G3 — FAIL. G4 — FAIL.**

## 12. New adversarial finding — A stronger classical tree flips the win

I implemented an independent in-memory sensitivity test using the same topology charge, value-bit budget, frozen scalar grids and decoder-visible tree structure.

The alternative replaces the fixed median for zero-bit nodes with a parent-conditioned reconstruction. Its parameters and allocation were selected exclusively on CAL32 before scoring the sensitivity variant on PROSP96.

The selected reconstruction uses the decoded parent value \(p\) and the decoder-known indicator \(L\) for a nonempty left subtree.

\[
\widehat x=\operatorname{clip}\bigl(12+0.75(p-14)+L,\;0,\;p\bigr)
\]

The original topology-preserving bounds are retained. CAL selected the 38-bit profile `[8,6,6,5,5,4,4]` from 196 admissible profiles.

### Independent sensitivity results

| Measurement | Registered tree | Stronger tree |
|---|---:|---:|
| CAL32 D | .001765579 | **.001513903** |
| PROSP96 full/ALL D | .002876593 | **.002578314** |
| PROSP96 full/IN D | .002626868 | **.002319706** |
| PROSP96 full/TAIL D | .005290607 | **.005078189** |

| RVQ comparison | Gain against registered tree | Gain against stronger tree |
|---|---:|---:|
| B=16, full/ALL | +0.671% | **−10.820%** |
| B=16, full/IN | +4.875% | **−7.721%** |
| B=16, extrap/ALL | +0.667% | **−10.825%** |
| B=256, full/ALL | +8.056% | **−2.581%** |

B=16’s full-range favorable count falls from 64/96 to **49/96**. Its paired Δ interval against the stronger tree is approximately `[−0.0011553, +0.0004043]`.

I separately verified the stronger tree’s execution.

- Exact 64-bit payload.
- Zero round-trip or permutation discrepancies.
- All 768 prospective tree topologies reproduced.
- Zero mismatches across 792,576 prospective SQLite maxima.
- CAL encoder p95 of 0.464459 ms.
- Prospective encoder p95 of 0.459287 ms, below the original 0.856104 ms ceiling.

**This reverses the nominal RVQ win, including the exhaustive full-range point estimate.**

This is a post hoc adversarial sensitivity analysis. It provides evidence that the registered classical comparator has material headroom. It does not constitute a newly preregistered prospective superiority result for the alternative tree.

## 13. G6 — Matched deployment compute

The original CAL timing and selected beam reconcile.

| Method | CAL D | CAL encoder p95 ms | Prospective p95 ms | Eligible on CAL |
|---|---:|---:|---:|---|
| Registered tree | .00176558 | .428052 | .378753 | Reference |
| B=1 | .00190628 | .194021 | .137760 | Yes |
| B=4 | .00152184 | .244096 | .238428 | Yes |
| **B=16** | **.00137041** | **.654731** | **.635943** | **Yes** |
| B=64 | .00133807 | 2.572279 | 2.523041 | No |
| B=256 | .00134643 | 9.684190 | 9.445331 | No |

The frozen ceiling is exactly **0.8561039 ms**.

B=16 is the lowest-CAL-loss eligible beam. Independent pinned-thread calibration timing reproduced the same beam choice. The recorded timing CSV contains aggregates, so original individual C2 latency samples cannot be independently reconstructed.

The latency subcondition passes. G6 also requires G3–G5, and G3/G4 fail.

**G6 — FAIL.**

## 14. G7 — Independent-domain transfer

Both WISDM workloads were reconstructed from subjects 1633–1650 using contiguous activity segments. The frozen Gowalla tables and selected beam were retained.

| Workload | Strongest baseline | B=16 loss | Baseline loss | Wins |
|---|---|---:|---:|---:|
| Timestamp gap | TwoHalfMax | .0259594 | .0012162 | 0/18 |
| Acceleration amplitude | Cartesian tree | .0137481 | .0012953 | 0/18 |

Both upper confidence bounds on Δ are negative. Neither workload approaches its registered 5% gain or 13/18 favorable-subject requirement.

The recorded original CPU expenditure of 59.277 seconds remains below the 180-second challenge cap.

**G7 — FAIL.**

## 15. Final C2 gates

| Gate | Audited decision | Reason |
|---|---|---|
| G1 | **PASS** | Verified authorized split, hashes and freeze, with sealed-overlap certificate limitation |
| G2 | **PASS** | Exact wire, allocations, SQLite and memoryless replay |
| G3 | **FAIL** | 0.671% gain, insufficient absolute reduction, CI crosses zero |
| G4 | **FAIL** | Corrected-range thresholds and positive lower bounds missed |
| G5 | **PASS** | Exact exhaustive search and substantial internal mechanism gains |
| G6 | **FAIL** | Timing passes, required G3/G4 fail |
| G7 | **FAIL** | Zero favorable subjects on either OOD workload |

**R16-C2 — UPHOLD KILL.**

The internal RVQ search and multiplicity result survives. The stronger in-memory tree further undermines the proposed classical-baseline superiority claim.

---

# Part C — Final independent adjudication

| Gate | R16-C1 | R16-C2 |
|---|---|---|
| G1 | PASS | PASS |
| G2 | **FAIL** | PASS |
| G3 | PASS | **FAIL** |
| G4 | PASS | **FAIL** |
| G5 | **FAIL** | PASS |
| G6 | **FAIL** | **FAIL** |
| G7 | **FAIL** | **FAIL** |
| **Passed** | **3/7** | **3/7** |
| **Verdict** | **UPHOLD KILL** | **UPHOLD KILL** |

Two scientific findings remain defensible.

1. **C1:** State-conditioned execution-aware VQ improves WISDM relay reconstruction under an explicitly charged seven-sample block delay.
2. **C2:** Joint search and multiplicity weighting materially improve the tested RVQ architecture internally.

Neither challenge establishes the broader registered claim. Neither qualifies for confirmation.

**Final firewall status: 0/17 locked confirmation holdouts opened during this audit.**

**Final confirmation authorization: DENIED for both challenges.**

All audit computations remained in memory. No repository artifacts were modified.