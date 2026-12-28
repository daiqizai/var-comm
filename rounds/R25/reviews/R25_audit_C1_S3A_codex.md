# R25-C1-S3A independent forensic audit

## Verdict — **REQUEST REVISIONS**

**Uphold `PHASE_A_MIXED` as a development-only scientific result. Withhold unconditional Phase-B freeze certification pending targeted corrections.**

The numerical evidence is strong. The remaining issues concern causal attribution, codec accounting and completeness of the audit exports. I found no evidence warranting a downgrade of Law 22.

**Locked confirmation holdouts remain sealed at 0/18.** I executed no Git commands, wrote zero files, performed no GPU inference and used the specified Python interpreter and environment for in-memory verification.

## 1. Independent numerical reproduction

I reconstructed all 480 individual-seed configurations and 96 five-seed aggregates from the 48,000 object records. I regenerated the 10,000 paired object-clustered bootstrap draws using PCG64 seed 2501 and verified their SHA-256 against the recorded digest.

| Independent check | Maximum absolute difference | Assessment |
|---|---:|---|
| Singleton/pair/triple nats | 9.04×10⁻⁹ | PASS |
| Adjacent/wide pair utilities | 9.70×10⁻⁹ | PASS |
| g₂, g₃ | 9.43×10⁻⁹ | PASS |
| κ₃ | 2.41×10⁻⁸ | PASS |
| V_AAA | 4.77×10⁻⁹ | PASS |
| κ₃ bootstrap CI endpoints | 5.19×10⁻⁸ | PASS |
| V_AAA bootstrap CI endpoints | 1.13×10⁻⁸ | PASS |
| 32 angular decompositions, CI endpoints | 4.22×10⁻⁹ | PASS |
| 48 reproducible paired mechanism contrasts, CI endpoints | 1.20×10⁻⁸ | PASS |
| H16 Full−Six | 4.51×10⁻¹⁰ | PASS |
| H16 Full−Static | 1.68×10⁻⁹ | PASS |
| H16 shuffle removal | 8.08×10⁻⁷ | PASS |
| Five-seed accuracy aggregation | 1.11×10⁻¹⁶ | PASS |

These discrepancies are consistent with the eight-significant-digit [object export](experiments/R25-C1_dinov2_stage3a_factorial/run_r25_c1_s3a.py#L2006).

Individual top-1 accuracies cannot be independently reconstructed from mean log utilities. I verified their five-seed aggregation and historical parity.

### Exact identities and H=16

| Check | Independent result |
|---|---:|
| Normalized Law 22 identity error | 2.64×10⁻¹⁶ |
| κ₃ = 1−2g₂+g₃ error | 1.33×10⁻¹⁵ |
| Exact-duplicate κ₃ idempotence error | 2.22×10⁻¹⁶ |
| Per-object duplicate-mask discrepancy | 0 |
| H16 multinomial count vectors | 245,157 |
| Six-count equivalence classes | 194,769 |
| Full-history Bayes accuracy | 0.9073213942 |
| Six-count Bayes accuracy | 0.7816965281 |
| Reproduced fast-versus-brute-force error | 1.31839×10⁻¹⁵ |

Independent multinomial enumeration reproduced every reported robust-weight interval, qualification count, passing-weight list and zero-gain exception count.

- **5,557** qualifying row-weight combinations.
- **4,644** passing combinations.
- **Zero** qualifying zero-gain exceptions.
- Minimum shuffle removal across all qualifying weights **128.9136%**.

The duplicate condition has numerically interchangeable optimal weights of 0.12 and 0.13. Their gain difference is below 10⁻¹⁸. This explains floating-point-dependent argmax choices.

### Frozen-weight survival

For `feature_avg/subset_beta`, 60°, H=16, **w=0.23**, the proposed Section 9 primary endpoint gives:

| Level | Passing seeds | All-seed shared passing interval |
|---|---:|---|
| L1 | 0/5 | 0.12–0.19 |
| L2 | 0/5 | 0.14–0.20 |
| L3 | 5/5 | 0.19–0.24 |
| M1 | 5/5 | 0.21–0.25 |

M1 reproduces Full−Six **0.00267939**, Full−Static **0.00802854** and shuffle removal **137.62%**.

The report’s 5/5 ladder results count seeds with *some* passing weight. Phase B must distinguish this exploratory criterion from survival at the preregistered weight.

## 2. R24-M1 historical parity

I compared 54 corresponding configurations directly against the [R24 Track B CSV](experiments/R24-C1_dinov2_law22/trackB_conditions_5seed.csv).

| Receiver at M1, 60° | R24 κ₃ | R25 κ₃ | Absolute difference |
|---|---:|---:|---:|
| `common_pose/subset_beta` | 0.1569317056 | 0.1569317056 | 0 |
| `indep_pose/fixed_beta1` vs log pool | 0.7479717353 | 0.7479717353 | 2.22×10⁻¹⁶ |
| `feature_avg/subset_beta` | 0.6895421954 | 0.6895421954 | 0 |

Across all 54 configurations, maximum κ₃ discrepancy was **1.33×10⁻¹⁵**. All three accuracy columns matched exactly.

**Minor correction:** the [hardcoded R24 feature-average reference](experiments/R25-C1_dinov2_stage3a_factorial/run_r25_c1_s3a.py#L1379) is `0.689496`. The actual historical CSV contains `0.6895421954213246`. The underlying R25 result is correct.

## 3. Mechanism and calibration audit

### Receiver implementation — PASS

I inspected the [receiver implementations](experiments/R25-C1_dinov2_stage3a_factorial/run_r25_c1_s3a.py#L369) and independently tested their indexing using 58,968 synthetic score comparisons against explicit phase enumeration. Maximum discrepancy was **3.33×10⁻¹⁶**.

| Receiver | Verified behavior |
|---|---|
| `common_pose` | Correct query/gallery offsets `(0,4,8)` |
| `wrong_pose` | Correct queries, deliberately scrambled gallery `(0,12,6)` |
| `wrong_pose_rev60` | Reversed gallery `(0,20,16)` |
| `indep_pose` | Independent phase minima using the same 24-phase gallery |
| `feature_avg` | Normalized feature fusion against normalized gallery prototypes |

The three phase-based receivers have exactly identical exported singleton utilities. The prototype receiver intentionally uses a different gallery representation.

Gallery, calibration and development positions are separated by the modulo-three split. I found no indexing error or development leakage into beta fitting, PCA fitting or quantization bounds. Object identities remain shared across these COIL splits, consistent with development-only evaluation.

### Beta ledger — PASS with an export qualification

| Check | Result |
|---|---:|
| Unique exported records | 1,200 |
| Factorial records | 960 |
| Codec records | 240 |
| Minimum beta | 22.17594863 |
| Maximum beta | 49.36953709 |
| Lower/upper boundary hits | 0 / 0 |
| Maximum recorded absolute gradient | 1.59×10⁻¹⁴ |
| Reconstructed factorial calibration NLL discrepancy | 8.44×10⁻⁹ |

All 48 reported beta-grid summaries reproduce exactly.

The [diagnostic fitting branch](experiments/R25-C1_dinov2_stage3a_factorial/run_r25_c1_s3a.py#L814) excludes an additional 80 fitted subset-size diagnostic betas from the ledger. Raw logits are unavailable for independently refitting the temperatures.

### κ₃ attribution — arithmetic upheld, causal interpretation qualified

| Level | Fixed-receiver contribution | Subsequent calibration contribution | Full geometry gate |
|---|---:|---:|---|
| L1 | 58.05% | 41.95% | FAIL |
| L2 | 63.65% | 36.35% | FAIL |
| L3 | 66.63% | 33.37% | PASS |
| M1 | **62.85%** | **37.15%** | PASS |

The [reported decomposition](experiments/R25-C1_dinov2_stage3a_factorial/run_r25_c1_s3a.py#L1338) reproduces.

For M1,

\[
0.747972-0.156932
=
\underbrace{0.371451}_{\text{receiver change at fixed beta}}
+
\underbrace{0.219589}_{\text{common-pose recalibration}}.
\]

However, the receiver and calibration factors interact substantially.

- Reversing the intervention order assigns **95.13%** to the receiver change and **4.87%** to recalibration.
- The interaction is **0.190793**, paired 95% CI **[0.087070, 0.252781]**.
- The originally reported 62.85% share has an exploratory paired bootstrap interval of approximately **[40.08%, 97.96%]**.

The fixed-beta comparison against the deliberately incorrect pose is more directly informative about alignment.

| M1 fixed-beta contrast | Estimate | Paired 95% CI |
|---|---:|---:|
| Common − wrong, ΔV₆₀ | +0.060608 | [0.030063, 0.108848] |
| Common − wrong, Δκ₃ | −0.201080 | [−0.345333, −0.115478] |
| Common − independent, ΔV₆₀ | +0.112201 | [0.054687, 0.206360] |
| Common − independent, Δκ₃ | −0.371451 | [−0.653253, −0.205166] |

Of the total M1 κ₃ gap, correct versus scrambled alignment accounts for **34.02%**, while the remaining difference between scrambled shared pose and independent pose accounts for **28.83%** along this decomposition.

The reversed-chirality comparison reports a much smaller ΔV₆₀ of +0.002408. Its aggregate arithmetic is consistent, but its paired CI cannot be independently regenerated because diagnostic object utilities were discarded.

**Scientific conclusion:** alignment contributes, rigid shared-phase constraints contribute, and recalibration contributes. The percentages describe an ordered decomposition. The evidence supports `PHASE_A_MIXED`.

## 4. Optical degradation and precision

**Degraded M1 equivalence check — qualified PASS.**

The [implementation](experiments/R25-C1_dinov2_stage3a_factorial/run_r25_c1_s3a.py#L655) compares degraded images through both the rounded PIL reference and the unrounded FP32 reference.

| M1 comparison, n=8 | Minimum cosine | Mean cosine |
|---|---:|---:|
| PIL uint8 FP32 vs GPU BF16 | 0.999136 | 0.999568 |
| Unrounded FP32 vs GPU BF16 | 0.997921 | 0.998776 |

Both recorded minima exceed 0.995. This is a small embedding-equivalence diagnostic. GPU inference was not repeated during this audit.

**L1 adjustment — transparently disclosed.** The initial 83.83% probe, adjustment to `(1.25,28,0.13)` and final 70.99% five-seed accuracy are consistent with the report. The original probe is represented by hardcoded records. Its raw measurements and separate compute charge are unavailable.

## 5. Codec and unequal-pair audit

### Analytical protocol arithmetic — PASS

All 48 [protocol rows](experiments/R25-C1_dinov2_stage3a_factorial/protocol_matched_codec.csv) reconcile with independently calculated mask probabilities, breakevens, normalization and retention relationships. Maximum arithmetic discrepancy was **3.33×10⁻¹⁶**.

For M1 `common_pose/subset_beta`:

| Pair assignment | Pair utility | λ* one block | ΔRS(3,2) systematic |
|---|---:|---:|---:|
| Uniform | 1.528259 | 0.098319 | −0.129203 |
| Fixed (0°,60°) | 1.511895 | 0.096273 | −0.137385 |
| Fixed (0°,120°) | 1.560986 | 0.102410 | −0.112839 |

The adjacent-pair masks agree exactly in the exported utilities. The fixed-pair correction is genuine and consequential.

### Codec implementation — qualified PASS

The [PCA-256 FP32 implementation](experiments/R25-C1_dinov2_stage3a_factorial/run_r25_c1_s3a.py#L1646) genuinely casts coefficients, reconstruction basis and mean through `np.float32`.

The previously missing Full-768 INT8 baseline is implemented across all seven masks. Its reported M1 comparisons reproduce arithmetically.

| M1 subset-beta receiver | PCA-256 INT8 Δ vs INT8 | Full-768 2-bit Δ vs INT8 |
|---|---:|---:|
| `common_pose` | +0.166071 | +0.151444 |
| `feature_avg` | +0.060265 | +0.048130 |

**Section 9’s exact serialized-rate requirement remains open.**

1. The INT8 and 2-bit simulations retain FP64 quantization bounds, and PCA-INT8 retains an FP64 basis and mean. The reported static metadata costs assume FP32.
2. Three PCA-256 INT8 descriptions occupy exactly 6,144 bits. Three Full-768 2-bit descriptions occupy 4,608 bits, leaving 1,536 bits unused unless padding is specified.
3. No serialized packet round-trip, actual metadata transmission or amortized cross-camera cooperation cost is demonstrated.
4. Codec object-level utilities are unavailable for independent reconstruction.

These issues limit claims of exact practical rate parity. The analytical coding-bypass evidence remains valuable.

## 6. Provenance, compute and holdout integrity

I independently hashed the actual development archive and checkpoint.

| Asset | Verification |
|---|---|
| COIL-100 ZIP | `fcb4b8b01c0778f416d8d7a09f45082c4f7075cc74743dcddd5c44307bd4afe7` — MATCH |
| DINOv2 safetensors | `7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362` — MATCH |
| Model configuration and preprocessing digests | MATCH |
| Development archive grid | Complete 100 × 72 |
| Development manifest locked overlap | 0 |
| Seven recorded artifact digests | 7/7 MATCH |
| Compute ledger versus summary | MATCH |
| Recorded wall charge | **205.8678 / 360 seconds** |
| Recorded GPU execution | 136.4201 seconds |

Every recorded stage satisfies its cumulative cap. The recorded run consumed 57.19% of its wall allowance. The separate L1 probe and final summary serialization are outside the verified main-run charge.

The inspected source uses the unlocked development archive exclusively. The recorded 0/18 is consistent with the manifest and source. It is a declared counter without an independent historical access log. My audit accessed **zero locked holdouts**.

## 7. Required revisions before Phase-B freeze certification

| Priority | Required correction |
|---|---|
| P1 | Replace “pure geometry = 62.8%” with the ordered fixed-beta receiver decomposition. Report the interaction and reversed-order sensitivity. |
| P1 | Resolve serialized codec precision, metadata, padding and cooperation accounting, or explicitly restrict the protocol claims to analytical simulations. |
| P1 | Export diagnostic object utilities, diagnostic fitted betas and complete conditional-shuffle results. Preserve the reproducible bootstrap specification and draw digest. |
| P2 | Correct the stale R24 feature-average reference and distinguish frozen-weight survival from best-weight survival. |
| P2 | Preserve the original L1 probe receipt and account for its compute separately. |

## Final disposition

**REQUEST REVISIONS — retain `PHASE_A_MIXED`.**

The numerical Law 22 result, M1 feature-average survival, geometric sensitivity and calibration contribution all withstand independent scrutiny. The remaining deficiencies are bounded and correctable.

Phase-B preregistration drafting can proceed with separate fixed-beta mechanism and frozen-weight survival endpoints. Final freeze certification should follow resolution of the P1 issues.

**Confirmation access remains unauthorized. Keep all 18 locked holdouts sealed.**