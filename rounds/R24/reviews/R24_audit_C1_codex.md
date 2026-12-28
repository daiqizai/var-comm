# R24-C1 independent forensic audit

## Verdict — **UPHOLD `PASS_STAGE2_LAW22_CONFIRMED`**, with scope restrictions

The evidence supports Law 22 survival on frozen DINOv2-wReg-B under **specific non-saturated receiver architectures**, alongside a substantial complementarity–redundancy barrier for `common_pose`.

I would retain the Stage-2 verdict. I would withhold unconditional certification of the protocol-cost implementation, the universal shuffle-removal claim, and the proposed geometric explanation.

**Round 24 locked confirmation holdouts must remain sealed at 0/18.**

I conducted this audit entirely through read-only, in-memory Python verification using the specified interpreter and environment. I executed no Git commands, wrote no files, accessed no locked holdouts, and performed no GPU inference.

---

## 1. Stage-gate assessment

| Gate | Independent assessment | Principal finding |
|---|---|---|
| S1 | PASS with provenance caveats | Correct archive, image grid, channel laws, model configuration and recorded budget |
| S2 | PASS | All exported mathematical identities reconcile. Independent Track A reconstruction succeeded |
| S3 | PASS with statistical caveats | Antagonism and the registered pixel sign flip reproduce, although one seed is borderline |
| S4 | QUALIFIED PASS | Exact history enumeration and stipulated breakeven formulas reproduce. Two shuffle exceptions and codec accounting issues require disclosure |
| S5 | PASS for development evidence | All seven artifacts reconcile. Missing intermediate evidence prevents complete independent neural replay |

The governing criteria are [R24 adversarial review, Section 3](rounds/R24/reviews/R24_adversarial_review.md#L34).

## 2. Artifact integrity and mathematical replay

I audited all seven files in [the experiment directory](experiments/R24-C1_dinov2_law22/).

| Artifact | Verification |
|---|---|
| `trackA_bridge_5seed.csv` | 270/270 rows, independently reconstructed from COIL-100 |
| `trackB_conditions_5seed.csv` | 945/945 rows, numerical and structural replay |
| `protocol_breakevens.csv` | 138/138 rows, analytical recomputation and cross-table reconciliation |
| `pilot_summary.json` | Seed aggregates, hypotheses, controller summaries and adjudication reconciled |
| `PILOT_REPORT.md` | All 58 receiver rows, 24 protocol rows, timing and classification tables reconciled |
| `compute_charge.jsonl` | Exact agreement with JSON ledger and totals |
| `run_r24_c1.py` | Source inspection and recorded SHA-256 verification |

All six recorded artifact digests matched. The full experimental grid contains 1,215 unique receiver-result keys, with no missing combinations.

### Maximum absolute errors

I reconstructed environment expectations directly from the saved utility levels and independently checked the normalized identities.

| Quantity | Independent CSV replay | Runner's recorded maximum |
|---|---:|---:|
| \(\left|E_H[\tilde U]-E_L[\tilde U]-\kappa_3/16\right|\) | \(3.331\times10^{-16}\) | \(3.886\times10^{-16}\) |
| \(\left|\kappa_3-(1-2g_2+g_3)\right|\) | \(1.332\times10^{-15}\) | \(1.360\times10^{-15}\) |
| \(\left|\kappa_3(D)-1\right|\) | \(4.352\times10^{-14}\) | \(4.352\times10^{-14}\) |
| Single-view utility variation across spacings | \(2.220\times10^{-16}\) | — |
| Within-mask `single_range` | Not exported | \(8.882\times10^{-16}\) |

All available errors comfortably satisfy the registered tolerances. The slight differences arise because the runner checks original eight-mask utilities on calibration and evaluation data, while the CSV exports grouped evaluation utilities.

### Independent Track A reconstruction

I decoded all 7,200 unlocked images, recreated the mod-3 splits, regenerated the seeded Gaussian perturbations, independently implemented the receivers and calibration, and reconstructed the bootstrap and history calculations.

Across all 270 rows:

- Maximum absolute accuracy discrepancy was \(9.992\times10^{-16}\).
- Maximum utility discrepancy was \(2.557\times10^{-12}\) nats.
- Maximum \(\kappa_3\) discrepancy was \(2.093\times10^{-12}\).
- Maximum CI endpoint discrepancy was \(2.309\times10^{-12}\).
- Robust, qualifying and passing weight counts matched exactly.
- Maximum H16 Full-minus-Six discrepancy was \(3.280\times10^{-14}\).

The independently fitted Track A betas ranged from **0.107955 to 1.559878**.

The [bounded calibration implementation](experiments/R24-C1_dinov2_law22/run_r24_c1.py#L422) correctly restricts solutions to \([10^{-4},100]\). I found no route returning positive infinity.

However, the JSON exports only `beta_bounds`. Actual fitted neural betas, boundary-hit counts, per-object utilities and calibration action gaps are absent. Consequently, zero infinite betas is supported by code inspection and successful execution, but cannot be independently certified from a complete neural calibration ledger.

---

## 3. Exact H16 history enumeration

I independently enumerated the multinomial count vectors using integer probability numerators, separate six-count aggregation and rational likelihood-ratio grouping.

| History | Count vectors | Six-count classes | Six-count Bayes | Full Bayes |
|---:|---:|---:|---:|---:|
| 4 | 330 | 329 | 74.03564% | 74.36523% |
| 8 | 6,435 | 6,105 | 78.40556% | 82.50580% |
| 16 | 245,157 | 194,769 | **78.16965%** | **90.73214%** |

All agree with the published results.

The exact midpoint coefficient is

\[
G_{\mathrm{Full-Six,mid}}
=\frac{0.9073213942267314-0.7816965280614067}{32}
|\kappa_3|
=\boxed{0.003925777067666399|\kappa_3|}.
\]

The claimed \(0.003926|\kappa_3|\) approximation is correct.

Two thresholds deserve separate interpretation:

- **0.224** is the necessary width condition for three consecutive robust grid weights with margin 0.002.
- **Approximately 0.25473** is the midpoint magnitude needed to reach a Full-minus-Six gain of 0.001 under the ideal matched calculation.

The actual calibrated, discretized controller must still satisfy the empirical thresholds.

### Conditional shuffle — one genuine qualification

All **1,079 rows with at least one qualifying weight** report a representative shuffle-removal fraction above 80%. The minimum reported fraction is 125.96%. Values above 100% are mathematically possible when the shuffled controller performs worse than Six-count Bayes.

I also checked consistency of all 1,173 nonblank reported shuffle results against the independent H16 posterior decision distributions. The other 42 rows have zero reported incremental and static gains.

However, my complete Track A reconstruction exposed two exceptions among 1,784 qualifying weight instances.

| σ | Seed | Receiver | Spacing | Weight | Full−Six |
|---:|---:|---|---:|---:|---:|
| 1.85 | 2403 | `late_probability` | 120° | 0.18 | Effectively zero |
| 2.00 | 2403 | `late_probability` | 120° | 0.19 | Effectively zero |

The calibration action gaps have the same positive sign in both environments, even though the evaluation reversal qualifies. All calibrated history controllers therefore select AAA. There is no positive incremental gain to remove.

The [implementation](experiments/R24-C1_dinov2_law22/run_r24_c1.py#L1631) assigns zero removal when the denominator is negligible and correctly excludes these weights from passing.

**Consequently, the literal claim that every qualifying weight achieves ≥80% removal is false.** The narrower claim covering passing weights survives. Track B's unreported individual weight results remain independently unverified.

---

## 4. The headline DINOv2 M1 architecture split

### Reconstructed five-seed results at 60°

| Receiver | Acc 1 | Acc 3 | \(g_2\) | \(g_3\) | \(\kappa_3\) [95% CI] | Angular share | H16 seeds passing |
|---|---:|---:|---:|---:|---|---:|---:|
| `common_pose` | 15.48% | 21.59% | 0.5283 | 0.2134 | **0.1569** [−0.0643, 0.2982] | **80.54%** | **0/5** |
| `feature_avg` | 16.69% | 19.54% | 0.1960 | 0.0815 | **0.6895** [0.6577, 0.7181] | 33.16% | **5/5** |
| `late_probability` | 15.48% | 20.55% | 0.2081 | 0.0911 | **0.6749** [0.5425, 0.7470] | 26.78% | **5/5** |
| `log_opinion_pool` | 15.48% | 17.75% | 0.1508 | 0.0496 | **0.7480** [0.6504, 0.8040] | 30.02% | **5/5** |

Source: [PILOT_REPORT.md, M1 results](experiments/R24-C1_dinov2_law22/PILOT_REPORT.md#L61).

### Why `common_pose` behaves differently

The mathematical explanation is unambiguous.

For `common_pose`,

\[
\kappa_3=1-2(0.528259)+0.213449=0.156932.
\]

The second view supplies a large incremental utility gain. The third view supplies a smaller additional gain. The resulting second-order complementarity substantially suppresses the third-order interaction.

Its normalized AAA utility decomposition is

\[
V_D=0.687500,\quad
V_I=0.751894,\quad
V_{60}=1.018332.
\]

Thus:

- Stochastic recapture gain is **0.064394**.
- Angular gain is **0.266439**, with paired CI **[0.201228, 0.372869]**.
- Angular share is **80.5359%**.

The other receivers obtain considerably smaller angular gains. This is a substantive empirical difference.

### Is the pose matcher broken?

I found no indexing or cyclic-averaging bug in the [24-phase matcher](experiments/R24-C1_dinov2_law22/run_r24_c1.py#L535).

The code correctly:

- Applies identical relative shifts to query and candidate gallery phases.
- Preserves the mod-3 partition.
- Minimizes average active-view distance over one shared latent phase.
- Uses exact duplicate realizations for `0_D` and distinct realizations for `0_I`.
- Preserves single-view utility through cyclic permutation.
- Implements sparse galleries with deterministic nearest-phase assignment.

The shared-phase constraint plausibly eliminates candidate objects whose views match independently but cannot match the prescribed angular sequence together.

**This supports geometric complementarity as a plausible mechanism. It does not establish it causally.**

Three confounders remain.

1. **Calibration asymmetry.** `common_pose` and `feature_avg` fit separate subset-size betas for each spacing. The probability and log pools reuse the singleton beta. The observed interaction includes both fusion and recalibration effects.

2. **Gallery-model asymmetry.** `feature_avg` uses normalized class prototypes. `common_pose` searches phase-specific gallery embeddings. Their singleton utilities already differ, so their normalized interaction coefficients have different denominators.

3. **Known angular geometry.** The matcher receives exact relative angular offsets. This is legitimate for the specified controlled acquisition geometry, provided that geometry is predetermined or otherwise available to the receiver. Its robustness to imperfect geometry is untested.

Importantly, the common-pose three-view accuracy rises from **16.67% for independent recapture to 21.59% at 60°**. Positive beta calibration cannot change its argmax. This supplies evidence that the angular improvement extends beyond temperature calibration.

The empirical receiver split is credible. The stronger assertion that exclusively 3D alignment caused the entire 80.5% share remains unproven.

### Is the H16 survival result substantial?

Yes, within the registered development experiment.

For M1 `feature_avg`, **all five seeds independently select \(w=0.23\)** as their reported best qualifying weight.

| Metric at \(w=0.23\) | Five-seed range | Required |
|---|---:|---:|
| Full−Six | 0.002659–0.002702 | ≥0.001 |
| Full−Static | 0.007697–0.008649 | ≥0.002 |
| Shuffle removal | 135.01%–138.94% | ≥80% |
| \(\kappa_3\) | 0.6822–0.6937 | ≥0.224 |

This directly supports the survival verdict even under a stricter common-weight interpretation.

The aggregate `common_pose` row has only one robust weight, zero qualifying weights, and Full−Six of 0.000550. Its failure is genuine under the registered grid.

Its wide object-clustered CI nevertheless crosses both zero and 0.224. The population-level barrier remains uncertain.

---

## 5. Is M1 scientifically meaningful?

**M1 is informative but unusually harsh.**

| Regime | Common-pose one-view accuracy | Three-view accuracy |
|---|---:|---:|
| DINOv2 Clean G24 | 100.00% | 100.00% |
| DINOv2 Clean G4 | 97.75% | 98.33% |
| DINOv2 Clean G2 | 94.50% | 98.50% |
| DINOv2 M1 | **15.48%** | **21.59%** |
| DINOv2 M2 | 2.41% | 1.88% |
| DINOv2 M4 | 1.03% | 1.09% |
| Matched pixels M1 | 76.23% | 94.58% |
| Track A σ=1.00 | 70.49% | 98.16% |
| Track A σ=2.00 | 20.64% | 64.64% |

M1 remains well above the 1% chance level, with positive singleton utility of 0.743–0.963 nats. It passes the registered non-saturation criterion convincingly.

The large jump from 94.50% clean G2 to 15.48% M1 leaves an important intermediate accuracy range unexplored. The matched pixels substantially outperform DINOv2 on the same degraded inputs.

The [degradation implementation](experiments/R24-C1_dinov2_law22/run_r24_c1.py#L692) follows the prescribed blur, cutout, noise and clipping sequence. I found no image mismatch between the two Track B backbones. Cutouts near the image boundary are truncated by the image extent.

I would classify M1 as a **severe, informative representation stress test**. M2–M4 are progressively dominated by near-chance recognition and unstable normalization. For example, M4 common-pose singleton utility is only 0.00313 nats, and its aggregate bootstrap valid fraction is 66%.

The Stage-2 finding should rest primarily on M1.

---

## 6. Track A σ=2.00 sign flip

**The registered \(H_{\rm flip}\) test passes on 5/5 seeds.** I independently reproduced it from the original images.

| Seed | \(\kappa_3\) | 95% CI upper endpoint |
|---:|---:|---:|
| 2401 | −0.064249 | −0.013364 |
| 2402 | −0.056378 | **−0.000047** |
| 2403 | −0.079138 | −0.025132 |
| 2404 | −0.072083 | −0.017957 |
| 2405 | −0.084950 | −0.028449 |
| **Aggregate** | **−0.071333** | **−0.019629** |

The aggregate 95% CI is **[−0.125079, −0.019629]**.

The [bootstrap implementation](experiments/R24-C1_dinov2_law22/run_r24_c1.py#L1128) correctly resamples 100 objects with replacement, retains the associated poses and realizations, and renormalizes utility inside each bootstrap sample. It uses 1,000 paired draws with PCG64 seed 2206.

Seed 2402 is fragile. In my additional sensitivity test, only **70 of 100** fresh sets of 1,000 bootstrap draws retained a negative upper endpoint. Pooling those 100,000 additional draws gave approximately −0.001062.

The registered result stands, with a Monte Carlo sensitivity disclosure. The five seeds reuse the same 100 objects, so they do not constitute five independent populations.

None of the five reaches \(|\kappa_3|\ge0.224\). This is evidence of a small negative interaction and a practical adaptation barrier.

---

## 7. Protocol-cost and leakage audit

### Analytical breakevens

All 138 rows satisfy the stipulated formulas.

| Identity | Maximum absolute residual |
|---|---:|
| \(\lambda^*_{+1}=0.125(1-g_3)\) | 0 |
| \(\lambda^*_{+2}=0.1875(1-g_3)\) | 0 |
| \(\Delta_{\rm RS32,sys}=-0.0625-0.3125g_3\) | \(2.220\times10^{-16}\) |
| Nonsystematic RS(3,2) | \(2.220\times10^{-16}\) |
| Lossless three-in-two upper bound | \(2.498\times10^{-16}\) |
| RS(3,1) required normalized utility and retention | 0 |
| Measured compressed utility and delta consistency | \(2.220\times10^{-16}\) |

Systematic RS(3,2) is inferior in all 138 exported comparisons.

### Important hidden assumption — unequal view pairs

The [protocol calculations](experiments/R24-C1_dinov2_law22/run_r24_c1.py#L1938) use average pair utility. This is exact for the specified symmetric or uniformly pair-averaged protocol.

A triple at 0°, 60°, 120° contains two adjacent pairs and one 120° pair. Their utility need not coincide.

My independent Track A σ=2.00 reconstruction gives normalized pair utilities of 1.784134 and 1.799473. Using a fixed adjacent pair would change the systematic RS(3,2) comparison by approximately −0.002556 and the one-block interleaving comparison by −0.000639.

Those corrections are comparable to some reported adaptation gains. Future protocol claims must specify pair assignment or average explicitly over assignments.

### PCA, quantization and calibration leakage

I found **no dev_eval-to-calibration leakage** in [the compressed receiver implementation](experiments/R24-C1_dinov2_law22/run_r24_c1.py#L1692).

The following are fitted exclusively on calibration data:

- PCA mean, covariance and eigenvectors.
- PCA-coordinate quantization bounds.
- Full-feature quantization bounds.
- Compressed three-view calibration betas.

The evaluation singleton utility enters the reported normalization after fitting. That is legitimate evaluation accounting.

### Genuine codec precision and rate-accounting issues

The code contains a specific implementation discrepancy.

At [lines 1736–1738](experiments/R24-C1_dinov2_law22/run_r24_c1.py#L1736), the purported `pca256_fp32` coefficients remain FP64 throughout projection and reconstruction. They are never rounded through FP32. The result therefore represents an approximate FP32-rate proxy.

Furthermore:

- PCA256 INT8 uses 2,048 bits, exactly one-third of a 768-dimensional INT8 payload.
- Full768 2-bit uses 1,536 bits, one-quarter of that INT8 payload.
- The uncoded receiver uses floating-point embeddings. An independently quantized full-INT8 baseline is missing.
- The experiment assumes shared PCA/quantization information and sensor access sufficient to construct the joint coded payload. Those deployment costs are unmeasured.

The analytical retention thresholds are correct. Exact end-to-end rate-matched codec superiority remains uncertified.

### M1 bypass results

| Receiver | +1 latency threshold | +2 total threshold | RS32 delta | RS31 required retention | PCA256 INT8 delta | 2-bit delta |
|---|---:|---:|---:|---:|---:|---:|
| `common_pose` | 0.0983 | 0.1475 | −0.1292 | 85.04% | +0.1645 | +0.1499 |
| `feature_avg` | 0.1148 | 0.1722 | −0.0880 | 92.34% | +0.0591 | +0.0470 |

Source: [protocol_breakevens.csv](experiments/R24-C1_dinov2_law22/protocol_breakevens.csv#L40).

These bypass gains substantially exceed the measured H16 adaptation increments. Law 22 survival alone cannot establish deployment superiority over feasible coding or interleaving alternatives.

---

## 8. Assets, compute and provenance

**COIL-100 ZIP SHA-256 independently verified**

`fcb4b8b01c0778f416d8d7a09f45082c4f7075cc74743dcddd5c44307bd4afe7`

All 100 × 72 images decoded as 128×128 RGB. The development manifest reports zero locked-holdout overlap.

The local DINOv2 configuration matches the 768-dimensional, four-register architecture. The local weights file is 346,358,296 bytes, with SHA-256:

`7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362`

The runner does not bind that checkpoint digest into its result summary, limiting retrospective proof of weight identity.

The recorded preprocessing comparison uses eight clean images and obtains minimum CLS cosine 0.99785. The actual extraction uses GPU bicubic preprocessing and BF16 inference. Exact equivalence on degraded inputs was not established. The benchmark processes 1,000 images in batches, rather than 1,000 distinct batch executions.

| Stage | Cumulative wall seconds | Cap |
|---|---:|---:|
| S1 | 52.4782 | 90 |
| S2 | 198.8532 | 420 |
| S3 | 204.4633 | 540 |
| S4 | 211.4354 | 660 |
| S5 | 211.4832 | 720 |

**Total recorded charge is 211.4836 seconds, or 3.5247 GPU-minutes.** This is 29.37% of the authorized cap. Final report and JSON serialization occur after the total timer is sampled, a minor accounting omission with ample remaining headroom.

The [compute ledger](experiments/R24-C1_dinov2_law22/compute_charge.jsonl) and summary agree exactly.

The reviewed loader accesses the unlocked development archive and model. The recorded holdout count is zero. It is a declared counter rather than a comprehensive filesystem-access trace. I found no evidence of holdout use.

---

## 9. Required Stage-3 confirmation design

I recommend the following as a **new preregistration requirement** before any future independent non-COIL confirmation evaluation.

### Phase A — resolve mechanisms using unlocked development data

1. Freeze the existing receiver implementations and add a factorial comparison of correct shared pose, deliberately incorrect relative pose, independently optimized poses and prototype fusion.
2. Cross those receivers with singleton-fixed beta and subset-size calibration. Save every fitted beta and boundary hit.
3. Include intermediate optical degradation levels targeting approximately 30–70% one-view accuracy, alongside the original M1 stress condition.
4. Export per-object, per-mask calibration and evaluation utilities, exact selected weights, conditional-shuffle results and bootstrap draws.
5. Correct the FP32 codec simulation and compare genuinely matched serialized payloads, including coding metadata, available sensor cooperation and fixed versus randomized pair assignments.

### Phase B — freeze one independent confirmation experiment

Before accessing a new non-COIL holdout, lock the following design and obtain separate authorization for its one-time execution.

| Component | Proposed frozen specification |
|---|---|
| Independent sources | New multi-view dataset with object-disjoint calibration, development and confirmation identities |
| Sample size | At least 100 independent confirmation objects, increased if a development-only power calculation requires it |
| Backbone | Frozen DINOv2-wReg-B with checkpoint and preprocessing digests |
| Primary positive receiver | `feature_avg`, 60°, \(w=0.23\), H=16 |
| Primary mechanism receiver | `common_pose`, identical views and channel |
| Controls | Exact duplicate, independent recapture, 30°/60°/120°, wrong-pose alignment, log pool, late probability and matched pixels |
| Randomization | Five frozen seeds, three cyclic realizations |
| Channel | Original L/H eight-mask distributions and matched six-count history |
| Positive survival gate | Full−Six ≥0.001, Full−Static ≥0.002, shuffle removal ≥80%, robust reversal and 5/5 seed survival at the frozen weight |
| Mechanism gate | Positive paired angular benefit and attenuation under deliberately incorrect geometry, with calibration held fixed |
| Uncertainty | Paired object-clustered CIs with at least 10,000 preregistered draws |
| Protocol gate | Exact matched-rate codec and latency-cost comparisons, including all required side information |

The angular mechanism and the existence of exploitable history information should have separate endpoints. Failure of either must remain reportable without replacing the primary receiver, degradation level or weight after inspecting confirmation results.

## Final disposition

**Retain `PASS_STAGE2_LAW22_CONFIRMED` as a receiver-dependent, development-only result.**

- **Confirmed:** numerical Law 22 identity, exact history advantage, pixel bridge replication, antagonism and M1 feature-average survival.
- **Supported but unresolved:** geometric origin of the common-pose suppression.
- **Qualified:** universal shuffle-removal compliance and exact codec-rate interpretation.
- **Unconfirmed:** independent cross-dataset generalization and practical superiority over coding bypasses.

The result merits a tightly controlled Stage-3 investigation. It does not yet justify a general deployment claim.

**Round 24 confirmation holdouts — 0/18 opened. Keep all 18 sealed.**