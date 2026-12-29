# R42-AUDIT — Independent Forensic Audit

**Protocol** `R42-REV-B7-v1`  
**Audited experiment** `experiments/R42-P1_msnbc_deliberate_collisions/`  
**Pre-data commit** `736978b20f0cc3e0bbc44a0aceba1c8edb78bb82`

All independent Python checks were executed from `/tmp` using in-memory scripts. No repository files, cached datasets, experiment artifacts, or Git state were modified.

---

## 1. Executive forensic verdict

| Assessment | Binding verdict |
|---|---|
| **Compliance and scientific validity grade** | **`INVALID_CONFOUND_FOUND`** |
| **Binding experimental disposition** | **`KILL_FAIL_PREREG_GATES`** |
| Numerical reproducibility | **PASS — exact reproduction** |
| Implementation bug affecting registered predictions | None found |
| Registered B3 implementation | Correct |
| Baseline adequacy | **FAIL — substantive counterexamples found** |
| P7 reliable-feedback control | P passes exactly, T fails |
| P8 specialized-encoder novelty | **KILL** |
| Structural superiority on real MSNBC histories | **NOT ESTABLISHED** |
| Frozen-policy collision contribution in P | Verified |

### Decisive finding

**A substantially stronger five-bit forward VQ achieves 94.833% on the same 12,000 observations, beating both P and T. A stronger collision-avoidance policy achieves 91.742%.**

Both counterexamples use training-derived initialization, the permitted communication alphabet, and six alternating optimization sweeps. Neither requires additional receiver information.

| Policy | Validation accuracy | Holdout accuracy | Correct / 12,000 |
|---|---:|---:|---:|
| Registered B6 | 87.404% | 87.833% | 10,540 |
| Registered B2/B3 | 87.613% | 88.008% | 10,561 |
| Registered P | 90.096% | 90.483% | 10,858 |
| Registered T | 90.260% | 90.700% | 10,884 |
| Stronger B3, distinct partitions | 91.383% | **91.558%** | 10,987 |
| Stronger B3, identical partitions | 91.575% | **91.742%** | 11,009 |
| Stronger unrestricted T | 91.723% | **91.850%** | 11,022 |
| Stronger five-bit B6 | **95.071%** | **94.833%** | **11,380** |

The additional searches are **post hoc forensic stress tests**. They cannot replace the registered results or constitute fresh confirmatory evidence.

The `INVALID_CONFOUND_FOUND` grade concerns the scientific attribution of competitive superiority. The registered numerical experiment itself reproduces exactly. The decisive confound is the dependence of the claimed advantage on weak initialization and optimization of its comparators.

Even without these counterexamples, the precommitted P7 decision rule independently mandates `KILL_FAIL_PREREG_GATES`.

---

## 2. Pre-registration, provenance and raw-data verification

### 2.1 G01 — Commit chronology and post-lock patch

I inspected `git log`, `git show`, the committed files, working-tree differences, artifact timestamps, and SHA-256 values.

| Event | Timestamp, UTC+08:00 |
|---|---|
| Pre-registration commit | 2026-12-29 15:25:36 |
| Recorded download start | 2026-12-29 15:26:02 |
| Recorded download completion | 2026-12-29 15:26:05 |
| Serialization patch | 2026-12-29 15:26:40 |
| Successful ingestion receipt | 2026-12-29 15:26:45 |
| Frozen models written | 2026-12-29 15:26:54 |
| Validation summary written | 2026-12-29 15:26:54 |
| Holdout results written | 2026-12-29 15:26:55 |

**The commit precedes the recorded download by 26 seconds.**

| Artifact | Independently computed SHA-256 | Result |
|---|---|---|
| `PREREGISTRATION.md` | `8bd04c16133e729b6e3f33ced3dbddbf4cf102ce2ba31be0aee272498e052408` | Exact |
| Original runner | `8dc8aba9cbb324f137130ffd81c14aff9d8fbaa978fc09073784ae6d337559ac` | Exact |
| Patched runner | `6a23e2646b53841e3f563fa50cbcffb1e778b28905a7ab8f148ff1934ebfa8fe` | Exact |
| Original `env_lock.txt` | `90b5b02d223a3034ae35f40cb80b39af66692fa21f1e2d7e599d71d6f2a0e581` | Verified |

The complete runner diff is confined to `fb_to_idx`, lines 163–164.

```diff
-        idx = (idx << 2) | ((n0[k] << 1) | n1[k])
-    return idx
+        idx = (idx << 2) | ((int(n0[k]) << 1) | int(n1[k]))
+    return int(idx)
```

I independently extracted and evaluated both Git versions of this function.

| Check | Result |
|---|---:|
| All possible binary feedback-function pairs | 65,536 |
| Different numerical indices | **0** |
| Differences from independently encoded normalized indices | **0** |
| Original return type | `numpy.int64` |
| Patched return type | `int` |
| Original JSON serialization | Reproduced `TypeError` |
| Patched JSON serialization | Successful |
| Calls from optimization or scoring | **0** |

The function has exactly one call site, at line 1458, constructing the serialized `fb_idx` metadata.

**Verdict — Pure serialization repair confirmed.** No effect on splits, optimization, tie-breaking, receiver fitting, predictions, or gates.

The accompanying `env_lock.txt` modification adds exactly one line containing the patched runner hash.

### 2.2 G01 and G03 — Formal provenance qualifications

There are three qualifications to the claimed pre-registration lock.

1. **The complete binding review was not committed.** Section 3, line 1390 of `R42_adversarial_review.md`, explicitly requires committing the complete section. Commit `736978b20` contains only `PREREGISTRATION.md`, `env_lock.txt`, and the runner. The review remains untracked.

2. **Python 3.10.12 was substituted for the specified Python 3.12 runtime.** This was disclosed before acquisition, and the relevant RNG streams reproduce exactly.

3. The receipt and file chronology support the stated acquisition and evaluation order. They cannot independently establish that the archive had never previously been accessed or that no earlier holdout read occurred. The available runner and artifacts provide no evidence of such leakage.

The first qualification matters particularly because the condensed local preregistration omits the full wording of P7, while the committed runner implements the stricter conjunction.

### 2.3 Independent Python RNG parity

Both interpreters were available locally and executed independently.

| Stream | CPython 3.10.12 SHA-256 | CPython 3.12.8 |
|---|---|---|
| All 989,818 shuffled IDs, seed 420701 | `e12fbb736afcd361ff097ef2dc13657625b2de82a69e51d97a9f13faefa44ffc` | Identical |
| All 24,000 query/erasure bits, seed 420702 | `6fda63cc84aa7af208d826accf144637f49056bf87556cb30cc840259b1ff876` | Identical |
| Permutation initialization rows, starts 2–15 | `c4acc809692315928bc084251a3082c7c1046e64a4813cfaf405eac35c4b5b5c` | Identical |

Both recorded RNG hash prefixes match.

I also confirmed the installed versions of NumPy `2.2.6`, SciPy `1.15.3`, scikit-learn `1.7.2`, and the recorded platform.

**Numerical RNG parity — PASS.**

### 2.4 G02 — Independent archive reconstruction

I decompressed the original cached archive, independently parsed its header and sequences, mapped categories by name, retained consecutive repeats, and reconstructed the first two distinct prefix keys and their last observed outgoing transitions.

| Property | Independent result | Discrepancy |
|---|---:|---:|
| Compressed bytes | 2,352,351 | 0 |
| Category names | 17 | 0 |
| Unexpected or duplicate categories | 0 | 0 |
| Numerical group-ID discrepancies | 0 | 0 |
| Original sequence rows | 989,818 | 0 |
| Invalid category tokens | 0 | 0 |

Archive SHA-256:

```text
d0ad0edf726fe265f956b43d2d02bf07b58b5c27df3fdbc7b02b7195061374a2
```

The exact header order is:

```text
frontpage news tech local opinion on-air misc weather msn-news
health living business msn-sports sports summary bbs travel
```

All eight editorial mappings match the binding review.

### 2.5 G03 — Independent split reconstruction

| Statistic | Train | Validation | Holdout |
|---|---:|---:|---:|
| Identifier region | 494,909 | 247,454 | 247,455 |
| Scanned until quota | 83,248 | 41,355 | 41,025 |
| Excluded length < 2 | 30,706 | 15,230 | 15,129 |
| Excluded insufficient distinct keys | 28,542 | 14,125 | 13,896 |
| Eligible selected | 24,000 | 12,000 | 12,000 |
| Unique exact histories | 17,423 | 9,277 | 9,346 |
| Rows sharing exact histories | 8,201 | 3,516 | 3,422 |
| Coincidence rate | 34.170833% | 29.300000% | 28.516667% |
| CSV row discrepancies | **0** | **0** | **0** |

The independently reconstructed CSVs match **byte for byte**, including row order, identifiers, values, state indices, and sequence hash fields.

| File | Reconstructed SHA-256 |
|---|---|
| `train_split.csv` | `4ff42397430458b286b206641def6a1a9ec3e32900ce775bd2a09ba6367a8b90` |
| `val_split.csv` | `c26df28aa7f0b4deb643bb55e08b1391376ebf507aff121efbfc86eb11b280b9` |
| `test_holdout_sealed.csv` | `a5f537f0a76394566ffdcd7e50cead0c85ad7510a44df3cb92c2b3b5c9fbb09b` |

All three pairwise row-ID intersections are **zero**.

Identical histories belonging to distinct row IDs were retained as required. The justified observational unit is an original sequence row. External identity independence cannot be established from this archive.

### 2.6 G04–G06 — Frozen model and receiver reconstruction

I independently implemented the source-state scoring and optimization over all 1,792 configurations, including the feedback constraints, receiver transcript aggregation, and deterministic ties.

For permutation updates, I used an independently constructed secondary assignment objective encoding lexicographic order.

| Verification | Result |
|---|---|
| P, T, B2, B3 — all 16 registered start scores | Exact |
| B5, B6 — all 16 registered start scores | Exact |
| Winning start and frozen native tables | Exact |
| B0 training conditional modes | Exact |
| All B8 receiver tables | Exact |
| All B9 receiver tables, independently refitted | Exact |
| Validation-selected receivers | Exact |
| Validation-selected B* | B2 native |
| Prohibited receiver information | None found |

The B9 refit reproduced every prediction across all ten receiver tables.

### 2.7 G08 — Resource accounting

| Resource | Recorded successful execution | Ceiling |
|---|---:|---:|
| GPU | 0 GPU-min | 0 |
| CPU | 12.488633 s | 600 s |
| Wall time | 11.435840 s | — |
| Process `VmHWM` | 283.195313 MiB | 2,048 MiB |
| Separately recorded `ru_maxrss` | 8,236.777344 MiB | — |

The successful runner's measurements fall within the cap using its process-specific `VmHWM`.

However, `run_pipeline`, lines 1974–2003, records the successful Python process. The available receipts do not account fully for the earlier failed execution or separate report preparation. The inherited-memory explanation also lacks an independent process trace.

**G08 assessment — Successful-run accounting supported. Full aggregate accounting remains unverified.** I found no affirmative evidence that the authorized CPU cap was exceeded.

---

## 3. Independent P1–P9 numerical recomputation

### 3.1 P1–P3 — Data integrity, retrieval and validation power

#### P1 — PASS

All required archive, mapping, identifier and split counts reproduce exactly.

#### P2 — PASS

Every retained key has eight observed destination values in training.

| Quantity | Recomputed |
|---|---:|
| Minimum distinct destinations | 8 |
| Training one-separating-profile mass under P | 14,997 / 24,000 |
| Training one-separating-profile proportion | 62.4875% |

#### P3 — PASS

The validation one-separating-profile stratum contains 7,475 source rows.

\[
p_a=\frac{7475}{24000}=0.3114583333333333
\]

\[
e_a=\frac{5139}{14950}=0.3437458193979933
\]

\[
\boxed{p_ae_a=\frac{5139}{48000}=0.1070625}
\]

This exceeds the registered \(1/56\) threshold.

I independently recomputed unconditional paired-test power over the complete support \(M=0,\ldots,12000\), using integer-recurrence null rejection thresholds.

| Validation comparison | Integrated W | Integrated L | Discordance | Exact power |
|---|---:|---:|---:|---:|
| P vs B2/B3 | 1,515 | 323 | 0.038291667 | ≈1.000000000000 |
| P vs B6 | 3,087 | 1,795 | 0.101708333 | 0.999984860542 |
| T vs B2/B3 | 1,502 | 231 | 0.036104167 | ≈1.000000000000 |
| T vs B6 | 3,112 | 1,741 | 0.101104167 | 0.999986052144 |

The integrated W/L counts have denominator 48,000 equiprobable validation outcomes. The independent sample size remains 12,000.

**Maximum absolute power discrepancy:** \(4.22\times10^{-15}\).

The runner truncates negligible distribution tails. This produces no material numerical or gate difference.

### 3.2 Skew-aware analytical ceilings

I independently sorted the 64 ordered destination-pair frequencies within each key pair, accumulated their top-8/16/32 masses, and enumerated the feedback partitions for the two interactive ceilings.

| Split | \(M_8\) | \(M_{16}\) | \(M_{32}\) | 5-bit ceiling | Avoidance ceiling | Unrestricted ceiling |
|---|---:|---:|---:|---:|---:|---:|
| Train | 83.504167% | 94.845833% | 98.950000% | 99.475000% | 98.382292% | 98.695833% |
| Validation | 83.516667% | 95.108333% | 99.291667% | 99.645833% | 98.472917% | 98.766667% |
| Holdout | 83.441667% | 94.683333% | 99.183333% | 99.591667% | 98.304167% | 98.664583% |

**Maximum absolute discrepancy against JSON: 0.**

The destination distributions and key-pair concentration statistics also reproduce.

These ceilings correctly warn that a stronger empirical one-way code could defeat the proposed protocols.

### 3.3 Complete held-out accuracy reconstruction

I reconstructed encoder actions directly from `frozen_models.json`, regenerated the query and erasure streams, and decoded every receiver variant.

| Protocol | Selected receiver | Native | B8 | B9 |
|---|---|---:|---:|---:|
| B0 | Native | 30.750000% | 30.750000% | 30.750000% |
| B1 | B8 | 86.116667% | 86.066667% | 86.116667% |
| B2 | Native | 88.008333% | 88.008333% | 86.391667% |
| B3 | Native | 88.008333% | 88.008333% | 86.391667% |
| B4 | B8 | 84.041667% | 84.783333% | 81.525000% |
| B5 | Native | 82.358333% | 82.358333% | 80.291667% |
| B6 | Native | 87.833333% | 87.833333% | 82.400000% |
| Ref-XOR | B8 | 88.775000% | 89.100000% | 86.508333% |
| P | B8 | 90.483333% | 90.508333% | 87.808333% |
| T | Native | 90.700000% | 90.700000% | 88.075000% |

All 30 validation accuracies and all 30 holdout accuracies match exactly.

The independent reconstruction of `per_unit_holdout.csv` yielded:

- **12,000 rows × 21 columns**
- **252,000 cells checked**
- **0 discrepancies**
- 5,959 realized erasures
- 6,041 delivered feedback events

B2 and B3 have identical predictions on every holdout observation.

### 3.4 P4 — Registered competitive comparisons

| Comparison | W | L | Net | Difference | Exact two-sided \(p\) |
|---|---:|---:|---:|---:|---:|
| P vs B* = B2 | 379 | 82 | +297 | +2.475000 pp | 1.112999e−46 |
| P vs B3 | 379 | 82 | +297 | +2.475000 pp | 1.112999e−46 |
| P vs B6 | 730 | 412 | +318 | +2.650000 pp | 3.665296e−21 |
| T vs B* = B2 | 379 | 56 | +323 | +2.691667 pp | 5.224888e−60 |
| T vs B3 | 379 | 56 | +323 | +2.691667 pp | 5.224888e−60 |
| T vs B6 | 738 | 394 | +344 | +2.866667 pp | 9.177996e−25 |

Every registered comparison exceeds 215 net wins and passes the strict exact significance requirement.

**P4 registered verdict — PASS.**

The broader competitive interpretation fails the stress audit in Section 4.

### 3.5 P5–P6 — Forced separation and mechanism localization

| Quantity | Ref-XOR | P | T |
|---|---:|---:|---:|
| Original accuracy | 88.775000% | 90.483333% | 90.700000% |
| Forced-separation accuracy | 84.041667% | 85.708333% | 85.191667% |
| Profile changes | 2,236 | 2,322 | 2,353 |
| Decision changes | 568 | 573 | 661 |
| Deliberate JR sources | 2,236 | 2,322 | 2,353 |
| Erased deliberate JR sources | 1,131 | 1,179 | 1,195 |
| Delivered deliberate JR sources | 1,105 | 1,143 | 1,158 |
| Overall W/L | 568/0 | 573/0 | 661/0 |
| Erased deliberate JR W/L | 568/0 | 573/0 | 580/0 |
| Erased non-JR W/L | 0/0 | 0/0 | 0/0 |
| Delivered W/L | 0/0 | 0/0 | 81/0 |
| Both profiles jointly recoverable among changes | 0 | 0 | 0 |
| Marginal-only changes under registered definition | 0 | 0 | 0 |
| Overall gain | +4.733333 pp | +4.775000 pp | +5.508333 pp |
| Overall exact \(p\) | 2.070105e−171 | 6.469079e−173 | 2.090272e−199 |
| Erased JR exact \(p\) | 2.070105e−171 | 6.469079e−173 | 5.053968e−175 |

**P5 and P6 registered numerical verdicts — PASS.**

P's intervention effect is particularly clean. All 573 positive decisions occur on erased deliberate joint-recovery events, with zero intervention losses.

T satisfies the registered P6 event-count criterion, although its causal decomposition requires correction in light of P7.

### 3.6 P7 — Reliable-feedback negative control

| Policy | Reliable original | Reliable forced | W/L | Difference | Exact \(p\) |
|---|---:|---:|---:|---:|---:|
| Ref-XOR | 96.391667% | 96.391667% | 0/0 | 0.000000 pp | 1 |
| P | 99.375000% | 99.375000% | 0/0 | 0.000000 pp | 1 |
| T | 99.266667% | 97.950000% | **158/0** | **+1.316667 pp** | **5.473822e−48** |

All values reproduce exactly.

**P7 joint verdict — KILL.**

The detailed causal explanation appears in Section 4.4.

### 3.7 P8 — Implementation novelty

| Comparison | W | L | Difference | Exact \(p\) |
|---|---:|---:|---:|---:|
| P native vs T native | 28 | 54 | −0.216667 pp | 0.005435925 |
| P native vs P B8 | 2 | 5 | −0.025000 pp | 0.453125 |
| P native vs P B9 | 335 | 14 | +2.675000 pp | 6.373867e−81 |
| P native vs T B8 | 28 | 54 | −0.216667 pp | 0.005435925 |
| P native vs T B9 | 337 | 48 | +2.408333 pp | 1.414762e−54 |

Even the validation-selected P+B8 receiver loses to native T, with 26 wins, 49 losses and \(p=0.0105821\).

**P8 verdict — `KILL_IMPL_NOVELTY`.**

### 3.8 P9 and `REPORT.md` accuracy

| Independent verification target | Maximum absolute discrepancy |
|---|---:|
| Raw split reconstruction | **0 bytes** |
| Per-unit CSV | **0 cells** |
| Registered optimization start scores | **0** |
| Frozen decoder entries | **0** |
| JSON validation accuracies | **0** |
| JSON holdout accuracies | **0** |
| JSON paired W/L and net counts | **0** |
| JSON paired exact p-values | **0** |
| JSON intervention and P7 statistics | **0** |
| JSON skew ceilings | **0** |
| JSON paired-test power | \(4.22\times10^{-15}\) |
| Report validation accuracies | 0.000500 pp |
| Report holdout accuracies | 0.000333 pp |
| Report paired effects | 0.000333 pp |
| Report discordance percentages | 0.005000 pp |
| Report displayed exact p-values | 0.000025 |
| Report skew ceilings | 0.004167 pp |

All displayed numerical discrepancies are explained by rounding.

**P9 numerical reproducibility — PASS.** Full P9 compliance remains qualified by the incomplete aggregate resource evidence and incomplete reporting described below.

---

## 4. Deep methodological and baseline stress audit

### 4.1 B3 — Was `B3 == B2` an implementation bug?

**No. The registered B3 implementation is correct. Its global optimality interpretation is false.**

#### Line-by-line implementation assessment

| Runner lines | Operation | Audit |
|---|---|---|
| 125–142 | Enumerate 16,384 normalized feedback assignments | Correct |
| 255–285 | Compute joint and separating payload utilities | Correct |
| 306–315 | Compute exact expected utility and deterministic ties | Correct |
| 317–320 | Force the uniquely separating profile | Correct |
| 343–347 | Compute per-profile collision and separation scores | Correct |
| 350–358 | Restrict B2 to 128 identical-partition assignments | Correct |
| 360–368 | Distinguish B3 forced separation from T optimization | Correct |
| 370–378 | Aggregate all four pair relations and maximize | Correct |
| 414–448 | Accumulate encoder-dependent receiver weights | Correct |
| 451–461 | Update unrestricted decoder by conditional majority | Correct |
| 479–525 | Perform registered starts and sweeps | Correct |
| 526–541 | Retain highest training iterate | Correct |
| 1273–1276 | Invoke B2 and B3 with distinct constraints | Correct |

The B3 score for a given decoder and key pair correctly implements

\[
S_{\rm B3}=
\begin{cases}
\max(2h_0,2h_1),& C,\\
h_1+r_1,& U_1,\\
h_0+r_0,& U_0,\\
\max(h_0+r_0,h_1+r_1),&D.
\end{cases}
\]

#### Exhaustive conditional verification

For the registered winning XOR decoder:

| Search | Best training score / 96,000 |
|---|---:|
| All 16,384 normalized assignments | **84,201** |
| Identical partitions | **84,201** |
| Distinct partitions only | 84,088 |

The global maximizing assignment **conditional on that decoder** is unique.

```text
g0 = g1 = [0,1,1,1,1,0,1,0]
(C,U,D) = (13,0,15)
```

I also exhaustively checked the realized holdout scores at this fixed decoder. The largest distinct-partition score was 10,543, below the registered 10,561.

Extending the ordinary B3 initialization schedule to 64 starts retained the same registered winner.

This establishes that the B2/B3 equality is mathematically legitimate for the winning decoder and search trajectory.

#### Counterexample 1 — Distinct partitions with decoder reoptimization

I constrained the feedback search to distinct normalized partitions and repeated the alternating optimization.

| Quantity | Result |
|---|---:|
| Winning start | XOR, start 0 |
| Training score | **84,363 / 96,000** |
| Validation | **87.689583%** |
| Holdout | **88.050000%** |
| Holdout correct | 10,566 |

```text
g0 = [0,1,1,1,1,0,1,0]
g1 = [0,1,1,0,1,0,1,0]
(C,U,D) = (9,7,12)
```

This improves on the registered B3 by five holdout decisions and 162 integrated training decisions.

The difference is small, but it directly falsifies the report's assertion that B3 outperformed every nonempty forced-separation stratum.

#### Counterexample 2 — Stronger empirical collision avoidance

I constructed a training-frequency-aware initialization using joint reconstruction coverage, described in Section 4.2, and then applied six B3 sweeps.

| Policy | Training score | Validation | Holdout |
|---|---:|---:|---:|
| Registered B3 | 84,201 | 87.612500% | 88.008333% |
| Strong B3, distinct partitions | 87,898 | 91.383333% | **91.558333%** |
| Strong B3, identical partitions | 88,154 | 91.575000% | **91.741667%** |

The distinct-partition witness is particularly decisive.

```text
g0 = [0,0,1,1,1,1,1,0]
g1 = [0,0,1,0,1,1,1,0]
(C,U,D) = (9,7,12)
```

Its decoder is specified below. Each eight-digit string contains the predicted values for keys 0–7, at one fixed payload.

| Payload | Profile 0 | Profile 1 |
|---:|---|---|
| 0 | `00000000` | `10030000` |
| 1 | `11111111` | `24011400` |
| 2 | `22222222` | `40000000` |
| 3 | `33333333` | `12141141` |
| 4 | `44444444` | `20120012` |
| 5 | `55555555` | `60000000` |
| 6 | `66666666` | `14162111` |
| 7 | `77777777` | `70001100` |

This is a legal unrestricted decoder with mandatory separation whenever possible.

| Registered policy vs stronger B3 | W/L | Difference | Exact \(p\) |
|---|---:|---:|---:|
| P vs distinct B3 | 421/550 | −1.075000 pp | 3.899639e−5 |
| T vs distinct B3 | 405/508 | −0.858333 pp | 7.276994e−4 |
| P vs identical B3 | 403/554 | −1.258333 pp | 1.183373e−6 |
| T vs identical B3 | 387/512 | −1.041667 pp | 3.445191e−5 |

The stronger identical-partition policy is also an admissible unrestricted interactive table. Its forced-separation intervention changes zero decisions.

This supplies a direct empirical challenge to the broader structural-necessity interpretation of P5.

### 4.2 B6 — Five-bit forward VQ is substantially underoptimized

This is the most damaging scientific finding.

#### Ordinary 64-start extension

I extended the registered random initialization schedule from 16 to 64 starts.

| Quantity | Result |
|---|---:|
| Registered winning initialization | GF(8) affine |
| Registered training score | 42,055 / 48,000 |
| Best additional random initialization | At most 41,742 / 48,000 |
| Extended winner | Original affine winner |
| Holdout | 87.833333% |

Additional uninformed random restarts failed to improve the result.

The registered winner reaches its final score after the first update:

```text
41820 → 42055 → 42055 → 42055 → 42055 → 42055 → 42055
```

The affine initial code is appropriate for a uniform source. MSNBC's highly concentrated destination distribution presents a different optimization problem.

#### Training-only coverage initialization

I used the following deterministic alternative.

1. Initialize eight constant reconstruction rows, guaranteeing at least one correct destination for every source.
2. Identify training states whose two destinations are not yet jointly reconstructed.
3. Construct another eight-key reconstruction row using a width-128 beam search. Its score is the newly covered training mass.
4. Remove newly covered states from the residual objective.
5. Repeat until 32 rows exist.
6. Apply the same six assignment/conditional-majority sweeps used by the registered VQ.

With the initial constant rows, maximizing joint coverage directly optimizes the uniform-private-query objective:

\[
A(C)=\frac12+
\frac{1}{2N}
\sum_X n_X
\mathbf1\{\exists c:C_{c,i}=a,\ C_{c,j}=b\}.
\]

Only training frequencies enter the construction.

The resulting code uses exactly 32 global reconstruction rows. The receiver knows its private key and the transmitted five-bit index.

#### Recomputed result

| Metric | Registered B6 | Stronger B6 |
|---|---:|---:|
| Training score / 48,000 | 42,055 | **45,741** |
| Training accuracy | 87.614583% | **95.293750%** |
| Validation accuracy | 87.404167% | **95.070833%** |
| Holdout accuracy | 87.833333% | **94.833333%** |
| Holdout correct | 10,540 | **11,380** |
| Validation-selected receiver | Native | Native |

The stronger codebook's row-major `uint8` SHA-256 is:

```text
6f1861032f5537625831bb203e9e4b2faa10d074c063f2646d2c49fe2063f52b
```

Its complete 32-row reconstruction table is:

```text
00000000 11111111 22222222 33333333
44444444 55555555 66676666 77777777
10000000 24011400 40000000 12141141
20120012 60000000 14162111 70001100
16411114 17131121 25601111 30700401
22715112 42631547 50000000 46136241
13111617 41442442 34010640 15117474
22406215 04677221 02055414 22537152
```

| Registered policy vs stronger B6 | W | L | Difference | Exact \(p\) |
|---|---:|---:|---:|---:|
| P | 353 | 875 | **−4.350000 pp** | 1.492800e−51 |
| T | 353 | 849 | **−4.133333 pp** | 1.366618e−47 |

An independent scalar episode-by-episode implementation reproduced all 12,000 decisions with zero discrepancies.

**Conclusion — The apparent five-bit superiority reverses under a stronger empirically initialized VQ.**

The registered B6 satisfies its frozen optimization procedure. That procedure produces a weak empirical baseline on this distribution.

#### Symmetric stress test of unrestricted T

To avoid giving the alternative methods an asymmetric optimization advantage, I also initialized unrestricted T from the same training-derived reconstruction rows and applied six sweeps.

| Comparison | Accuracy A | Accuracy B | W/L | Difference | Exact \(p\) |
|---|---:|---:|---:|---:|---:|
| Strong T vs strong identical B3 | 91.850% | 91.742% | 73/60 | +0.108 pp | 0.298071 |
| Strong T vs strong B6 | 91.850% | 94.833% | 267/625 | −2.983 pp | 8.112799e−34 |

The stronger T fails to establish significant superiority over the stronger avoidance policy and remains substantially behind the stronger five-bit one-way code.

These additional results reinforce the optimization-confound diagnosis. They do not prove the global optimum of any policy family.

### 4.3 B1 — Direct-value transmission

**G06 implementation verdict — PASS, with a defensible canonical-key convention.**

The registered B1 implements:

- Identity decoding \(d_s(q,m)=m\).
- Exhaustive feedback assignment optimization.
- Separation whenever possible.
- The smaller key's value as the canonical uninformative payload.
- B8 empirical MAP and B9 supervised transcript decoding.

For unequal destinations under uninformative feedback, transmitting either \(a\) or \(b\) earns one correct answer across the two uniformly queried keys. Consequently, changing the canonical endpoint alone cannot improve channel-integrated native accuracy.

It can change empirical transcript MAP decisions.

I independently optimized the canonical endpoint per key pair, allowing either orientation and fitting the associated receiver.

| Canonical policy | Validation native | Validation B8 | Holdout native | Holdout B8 |
|---|---:|---:|---:|---:|
| Registered smaller key | 85.981250% | 85.991667% | 86.116667% | 86.066667% |
| Always larger key | 85.981250% | 85.972917% | 85.958333% | 85.916667% |
| Training-optimal orientation | 85.981250% | 85.983333% | 86.150000% | 86.050000% |

One training-optimal orientation reverses the canonical key for pairs `(2,6)` and `(2,7)`.

I additionally computed a deliberately generous validation upper bound.

| Optimization allowance | Maximum validation accuracy |
|---|---:|
| Exact optimized pair orientation and receiver at frozen feedback | 86.108333% |
| Relaxed upper bound across all normalized feedback assignments and pair orientations | 86.481250% |
| Registered B* | **87.612500%** |

The relaxed calculation even allows separate favorable orientation choices within the receiver-score bound.

**B1 cannot change the registered B* winner through the requested canonical-key modification.**

### 4.4 P7 — Exact mechanism of T's reliable-feedback residual

The frozen T decoder has the following non-permutation rows.

| Profile | Query | Omitted value | Duplicated value | Reliable residual wins |
|---:|---:|---:|---:|---:|
| 1 | 3 | 3 | 4 | 15 |
| 1 | 4 | 4 | 1 | 45 |
| 1 | 5 | 5 | 1 | 46 |
| 1 | 6 | 6 | 1 | 52 |
| 1 | 7 | 3 | 2 | 0 |
| **Total** | | | | **158** |

Every one of the 158 reliable-feedback wins satisfies all of the following:

1. T selects profile 0.
2. Profile 0 collides and supports joint recovery.
3. Profile 1 separates the two keys.
4. The forced profile's decoder row omits the actual queried target.
5. T answers correctly while forced T cannot express the correct value.

The omission indicator reproduces the reliable residual win vector **exactly**, with zero unmatched observations.

This establishes the mechanism conclusively.

The description of all omitted self-values as rare is also misleading. For example, destination 3 represents approximately 44.03% of training destinations conditional on query key 3, and destination 5 represents approximately 31.04% conditional on query key 5.

#### Important correction to the report's causal decomposition

The report partitions the 661 wins into 580 erased and 81 delivered events. Those event counts are correct.

However, **77 of the 580 erased wins also remain wins when feedback is delivered**.

| T intervention event | W | L |
|---|---:|---:|
| Erased wins disappearing under reliable feedback | **503** | 0 |
| Erased wins persisting under reliable feedback | **77** | 0 |
| Delivered wins from row omission | **81** | 0 |
| Total | **661** | **0** |

Therefore, the more informative paired counterfactual decomposition is

\[
661=503+158
\]

and

\[
\boxed{5.508333\text{ pp}
=4.191667\text{ pp}
+1.316667\text{ pp}.}
\]

The 503 erasure-dependent wins remain highly significant under the descriptive exact paired calculation, \(p=7.63734\times10^{-152}\).

The distinction is essential:

- **580/0** is the registered erased deliberate-JR event statistic.
- **503/0** is the subset whose advantage disappears when feedback is reliably delivered.
- **158/0** is the reliable-feedback residual attributable to decoder support omission.

The report must preserve both analyses and avoid attributing all 580 wins exclusively to erasure.

### 4.5 Binding interpretation of P7

The binding review, lines 1805–1811, contains both an explicit exact-zero requirement for P and a broader instruction that a positive residual from another mechanism kills the claimed attribution.

The committed runner resolves any remaining ambiguity at lines 1758–1764.

```python
p7_T_no_other = inter_T[
    "reliable_feedback_negative_control_P7"
]["net_wins"] <= 0

p7_pass = p7_P_zero and p7_T_no_other
```

Lines 1839–1845 include `p7_pass` directly in the structural conjunction.

This logic was already present in commit `736978b20`. It was frozen before acquisition and was unaffected by the serialization patch.

The observed values are:

```text
p7_P_zero     = True
p7_T_no_other = False
p7_pass       = False
```

**Changing the joint criterion to a P-only criterion after observing T's residual would be a post-holdout relaxation of the precommitted decision rule.**

Accordingly:

- `KILL_FAIL_PREREG_GATES` is binding.
- `PASS_STRUCTURAL_ON_P_WITH_T_P7_CAVEAT` is inadmissible as the registered disposition.
- P's independently verified intervention effect remains reportable as a narrower empirical finding.

The stronger B3 and B6 counterexamples independently undermine an attempted structural-pass reinterpretation.

---

## 5. Mandatory reporting and next-step constraints

### 5.1 Final gate ledger

| Gate | Registered outcome | Independent audit |
|---|---|---|
| P1 — Data integrity | PASS | PASS |
| P2 — Nondegeneracy | PASS | PASS |
| P3 — Validation headroom | PASS | PASS |
| P4 — Competitive superiority | PASS | Exact registered PASS. Stronger baselines reverse the ranking. |
| P5 — Structural necessity | PASS | Registered interventions reproduce. Broader necessity contradicted by stronger avoidance. |
| P6 — Localization | PASS | Registered counts reproduce. T has 77 overlapping omission wins. |
| P7 — Reliable feedback | KILL | **KILL confirmed** |
| P8 — Implementation novelty | KILL | **KILL confirmed** |
| P9 — Reproducibility | PASS | Numerical PASS. Full-accounting qualification remains. |
| **Overall** | **`KILL_FAIL_PREREG_GATES`** | **`KILL_FAIL_PREREG_GATES`** |

### 5.2 Required corrections to `REPORT.md`

The following statements require correction or qualification.

| Location | Problem | Required correction |
|---|---|---|
| Line 4 | Claims Ref-XOR also achieves the headline competitive margins and p-values | Restrict the registered +2.475 to +2.867 pp range to P/T against the specified B2/B3/B6 comparisons |
| Line 12 | Describes a one-line patch | Describe one serialization-only diff hunk affecting two executable lines |
| Lines 15–16 | Presents successful-process measurements as complete accounting | Qualify the scope of recorded CPU and memory measurements |
| Line 22 | Calls all 989,818 sequences unique user sequences | Specify 989,818 distinct source row identifiers |
| Line 50 | Claims identical feedback partitions outperform any nonempty U | Restrict the statement to the frozen XOR decoder and registered search |
| Lines 73–81 | Omits two committed P8 paired comparisons | Include P vs T+B8 and P vs T+B9 |
| Line 91 | Attributes 580 erased wins entirely to erased JR | Disclose the 77 overlapping omission wins and 503 erasure-dependent wins |
| Lines 107–109 | Overstates complete certification and surviving structural status | Retain strict KILL and disclose the optimization confound |

For additional clarity, native Ref-XOR versus B2 obtains **1090/998**, a gain of **+0.766667 pp**, with \(p=0.0464021\). Ref-XOR+B8 versus B2 obtains **1089/958**, a gain of **+1.091667 pp**, with \(p=0.00405087\).

Neither reaches the registered minimum effect of \(1/56\). The report's headline assertion covering Ref-XOR is quantitatively false.

### 5.3 Mandatory wording for `R42_summary_zh.md`

The following wording accurately preserves the registered findings and independent counterexamples.

> **R42-P1 最终裁决为 `KILL_FAIL_PREREG_GATES`。独立审计确认存在基线优化混杂，科学有效性评级为 `INVALID_CONFOUND_FOUND`。**
>
> 在 UCI MSNBC.com 的 12,000 条独立留出序列上，预注册实验的全部模型、逐样本结果、配对统计及干预结果均得到独立复核。P 和 T 的准确率分别为 90.483% 和 90.700%，超过预注册 B2/B3（88.008%）及 B6（87.833%）。P 的强制分离干预产生 573 胜、0 负，全部位于反馈擦除且存在刻意联合恢复的事件中，可靠反馈下差异精确为零。
>
> T 的非置换解码表存在目标值缺失，导致可靠反馈下仍有 158 胜、0 负，触发预先冻结的联合 P7 否决条件。T 在主实验中的 580 个擦除获胜事件中，有 77 个在可靠反馈下仍然获胜。仅有 503 个获胜事件依赖于反馈擦除。
>
> 独立审计进一步发现，采用仅由训练集频率构造的更强初始化后，强制分离基线可达到 91.558%（不同反馈分区）和 91.742%（相同反馈分区），五比特单向任务感知 VQ 可达到 94.833%，均超过预注册 P 和 T。这些结果属于事后反例压力测试，不替换原预注册实验结果，也不构成新的独立确认性证据。
>
> 本轮保留均匀源条件下的解析定理，以及冻结 P 策略中刻意联合恢复的干预证据。真实 MSNBC 分布上的结构必要性、相对于充分优化的碰撞规避与五比特单向编码的优越性、专用编码器创新性均未得到建立。P8 否决专用编码器创新性，不据此启动神经网络扩展。

### 5.4 Mandatory wording for `STATUS.md`

> **R42-P1 — KILL_FAIL_PREREG_GATES / INVALID_CONFOUND_FOUND.** Independent numerical reproduction passed. Joint P7 failed because unrestricted T retained 158/0 reliable-feedback wins through decoder-row omission. P8 killed specialized-encoder novelty. Post hoc training-only initialization stress tests achieved 91.742% with collision avoidance and 94.833% with five-bit forward VQ, exceeding registered P (90.483%) and T (90.700%). Retain the uniform-source theorem and the frozen-P intervention observation. Real-distribution structural superiority remains unestablished.

### 5.5 Prohibited claims and next steps

The following claims are unsupported:

- `PASS_STRUCTURAL_ON_P_WITH_T_P7_CAVEAT` as the registered outcome.
- Global empirical optimality of B3, B6, P, or T.
- Superiority over adequately optimized five-bit forward coding.
- Universal necessity of deliberate collision selection on MSNBC.
- Attribution of all 580 erased T wins exclusively to erasure-dependent joint recovery.
- Specialized permutation-encoder superiority.
- Authorization for neural expansion based on these results.

Any future confirmation would require a separate, prospectively frozen protocol with stronger comparators, symmetric initialization opportunities, explicit treatment of decoder support omissions, unambiguous P7 semantics, and fresh independent evaluation observations.

The existing holdout has been consumed. It must remain historical evidence.

---

## Final binding decision

```text
R42-AUDIT

NUMERICAL_REPRODUCTION       = PASS_EXACT
POST_G01_SERIALIZATION_PATCH = VERIFIED_ZERO_SCIENTIFIC_EFFECT
B3_IMPLEMENTATION            = CORRECT
B1_IMPLEMENTATION            = CORRECT
BASELINE_ADEQUACY            = FAIL
P7_P                         = PASS_EXACT_ZERO
P7_T                         = KILL_158_W_0_L
P8                           = KILL_IMPL_NOVELTY

AUDIT_GRADE                  = INVALID_CONFOUND_FOUND
BINDING_DISPOSITION          = KILL_FAIL_PREREG_GATES

RETAIN_UNIFORM_SOURCE_THEOREM        = YES
RETAIN_FROZEN_P_INTERVENTION_FINDING = YES
REAL_DISTRIBUTION_SUPERIORITY        = NOT_ESTABLISHED
NEURAL_EXPANSION                     = NOT_AUTHORIZED
```

**The numerical experiment is reproducible. The claimed structural competitive advantage does not survive hostile baseline verification.**