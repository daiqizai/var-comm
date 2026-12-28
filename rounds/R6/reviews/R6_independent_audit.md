# R6-AUDIT — Independent raw-log and code audit

**Final disposition: BOTH KILL VERDICTS UPHELD. Confirmation remains blocked.**

I independently recomputed the numerical results, inspected both implementations, verified the communication ledgers, and performed additional CPU-only diagnostic replays on development data.

The most important finding is that **R6-P2's Oracle-FullRx failure survives exact packet-layout matching, removal of tile erasures, and changes to map-information weighting.** The failure reflects a mismatch between the linearized information objective and realized nonlinear ICP performance.

## 1. Executive disposition

| Audit item | R6-P1 | R6-P2 |
|---|---|---|
| `NUMERICAL_REPRODUCTION` | **PASS** | **PASS** |
| `CODE_AND_CONFOUNDER_AUDIT` | **CAVEATED** | **CAVEATED** |
| `HOLDOUT_INTEGRITY` | **PASS — 0/13 recorded** | **PASS — 0/13 recorded** |
| Bit accounting | PASS | PASS |
| Resource accounting | PASS | PASS |
| Reproduced gates | 2/8 | 3/10 |
| Verdict-changing implementation bug | None identified | None identified |
| `CONFIRMATION_AUTHORIZATION` | **BLOCKED (KILL UPHELD)** | **BLOCKED (KILL UPHELD)** |

The holdout disposition is based on recorded access events, source inspection and allowlisted data provenance. Application-level logs cannot prove the historical absence of every possible unlogged native or shell access.

### Audit execution

- Used the specified frozen Python 3.10.12 interpreter.
- Set the requested `TMPDIR`, disabled CUDA visibility and Python bytecode generation.
- Executed independent inline Python calculations directly from raw CSVs.
- Used saved reports and verdicts only for subsequent reconciliation.
- Performed separate forensic checks using cached packets, development images and TUM development geometry.
- Inspected all 24 current Python source files across the two experiments, plus P2's `risk.c` and relevant first-run implementation differences.
- No repository files were created, modified, deleted, committed or pushed.
- No confirmation dataset was opened for this audit.

---

# 2. Numerical reconciliation

## 2.1 Exact maximum absolute discrepancies

The Markdown reports round their numerical values. Consequently, comparisons against printed numbers have a small, nonzero rounding difference.

| Independent reconstruction | Exact `max_abs_diff` |
|---|---:|
| P1 per-image → Stage-A `(d,k)` table | **0.0** |
| P1 Stage-C crop → scene table, all numerical metrics | `4.547473508864641e-13` |
| P1 Stage-C primary raw scene MSE | `1.1368683772161603e-13` |
| P1 Stage-C primary calibrated scene MSE | `2.2737367544323206e-13` |
| P1 `REPORT.md`, 1,512 numerical comparisons | `0.00499794404375109` |
| P1 `gate_verdict.json`, 20 numerical evidence values | `0.003821605384416671` |
| P2 primary per-trajectory translation/rotation/failure table | **0.0** |
| P2 fixed-source per-trajectory translation/rotation/failure table | **0.0** |
| P2 `REPORT.md`, 546 numerical comparisons | `0.000499999999995282` |
| P2 `gate_verdict.json`, 300 numerical comparisons | `4.618527782440651e-14` |
| P2 CPU replay of primary Oracle, SourceOpt and U12 translation errors | **0.0** |

All checked Markdown values agree at their displayed precision. All checked gate decisions agree.

The largest P1 Markdown difference is the printed `−79.84%` bootstrap endpoint against independently calculated `−79.84499794404375%`. The largest P2 gate JSON difference is floating-point bootstrap accumulation.

**No material numerical discrepancy was found.**

---

# 3. R6-P1 — Stereo phase coherence

## 3.1 Raw-data integrity

| Raw artifact | Verified rows |
|---|---:|
| `stage_a_per_image.csv` | 147,456 |
| `stage_a_dk_table.csv` | 2,560 |
| `stage_b_per_crop.csv` | 58,368 |
| `stage_c_per_crop.csv` | 3,648 |
| `stage_c_per_scene.csv` | 456 |

The raw tables contain the expected configurations, with no duplicate primary keys or non-finite numerical entries.

Stage B required its own `stage_b_per_crop.csv`, since the Stage-C CSVs contain only Middlebury observations.

## 3.2 Stage A — Independent harmonic OLS

I constructed a full dummy-variable OLS design for the 32 disparity effects, eight phase effects and two harmonic coefficients.

\[
D_{dk}=a_d+b_k+
c\cos\left(\frac{\pi(d-k)}4\right)+
s\sin\left(\frac{\pi(d-k)}4\right).
\]

The main effects were normalized using \(\sum_k b_k=0\). Training used images 0–63, and evaluation used images 64–127.

### Primary fits

| Metric | ZNCC | RAFT-small |
|---|---:|---:|
| Held-out mean MSE | 25.314029 | 0.0807391 |
| \(c\) | −15.589552 | −0.00543378 |
| \(s\) | 0.455255 | −0.01503780 |
| Harmonic amplitude | 15.596198 | 0.01598942 |
| Modulation | **140.473632%** | **28.719308%** |
| Strict held-out \(R^2\) | **0.644774** | **−0.289804** |
| Centered held-out \(R^2\) | 0.713782 | 0.053819 |
| Hits within one pixel | **32/32** | **32/32** |

The independently derived main effects are reproduced below, rounded for readability and ordered by disparity or phase.

<details>
<summary>Recomputed OLS main-effect coefficients</summary>

**ZNCC \(a_d\)**

```text
53.361464 40.527876 35.098865 31.601061
28.960935 26.588630 24.541231 22.677051
21.208775 19.786650 18.560967 17.522261
16.535528 15.563196 15.006372 14.574122
14.334038 14.288814 14.292908 14.487188
14.865338 15.398852 16.027774 16.932040
18.023601 19.192308 20.479559 21.903306
23.704988 25.773338 28.079393 30.666706
```

**ZNCC \(b_k\)**

```text
-0.819907 -0.806760 -0.433975  0.072444
 0.154310  0.406577  0.771240  0.656072
```

**RAFT \(a_d\)**

```text
0.036961 0.050562 0.053649 0.049124
0.045147 0.055279 0.063951 0.059822
0.053205 0.072856 0.081545 0.064887
0.067884 0.090425 0.088558 0.092877
0.101580 0.102774 0.101275 0.095035
0.107211 0.191660 0.129480 0.104989
0.167935 0.177159 0.134342 0.181644
0.207847 0.274081 0.164262 0.295183
```

**RAFT \(b_k\)**

```text
 0.008693  0.012216  0.002809  0.001124
 0.010447 -0.022276 -0.014629  0.001616
```

</details>

### Gradient-weighted covariance and linearized predictors

The predictors were independently double-centered within their respective splits. Regression slopes were fitted exclusively on training cells.

| Predictor | ZNCC strict | ZNCC centered | RAFT strict | RAFT centered |
|---|---:|---:|---:|---:|
| Linearized | 0.731206 | 0.802152 | −0.154686 | 0.505692 |
| Covariance | 0.551865 | 0.618789 | −0.134659 | 0.572667 |
| Joint | 0.662464 | 0.731869 | −2.718988 | −0.807003 |

**G4 correctly fails under the strict definition.**

The centered RAFT results offer evidence for a phase-dependent relationship conditional on removing held-out main effects. They do not establish strict out-of-sample prediction.

### Important G3 interpretation caveat

Both matchers' empirical held-out minima occur at exactly \(k=d\bmod8\) in every disparity bin.

However, the fitted RAFT harmonic has a large sine component relative to its cosine component. Its harmonic-only predicted minimum is two phase bins away from the empirical optimum in all 32 bins.

| Definition of phase prediction | ZNCC | RAFT |
|---|---:|---:|
| Physical prediction \(d\bmod8\) | 32/32 | 32/32 |
| Training harmonic alone | 32/32 | 0/32 |
| Training harmonic plus phase main effect | 32/32 | 16/32 |

The registered physical-alignment interpretation supports the reported G3 PASS. The stronger statement that the fitted harmonic predicts RAFT's optimum would be incorrect.

This caveat weakens the mechanism claim further.

---

## 3.3 G5 — Why the anti-aliased control failed

### Recomputed controls

| Arm | Matcher | Amplitude | Modulation | Strict \(R^2\) |
|---|---|---:|---:|---:|
| VAE0 | ZNCC | 15.596198 | 140.47% | 0.644774 |
| VAE0 | RAFT | 0.015989 | 28.72% | −0.289804 |
| VAE3 | ZNCC | 15.761507 | 136.85% | 0.747304 |
| VAE3 | RAFT | 0.056585 | 104.08% | 0.096577 |
| Tight | ZNCC | 16.106178 | 131.61% | 0.750868 |
| Tight | RAFT | 0.035658 | 85.92% | 0.223646 |
| Identity | Both | Numerical zero | 0% | Undefined |
| Decimate | ZNCC | 49.708409 | 118.74% | 0.641524 |
| Decimate | RAFT | 4630.264052 | 190.84% | 0.502372 |
| aa0 | ZNCC | 7.603742 | 209.35% | 0.764982 |
| aa0 | RAFT | 0.023939 | 71.99% | −0.108921 |

VAE3 and tight-crop results are descriptive 32-image in-sample checks.

The independently reconstructed amplitude ratios are

- ZNCC — **48.75382160538442%**
- RAFT — **149.71628410372085%**

Both exceed the registered 25% limit.

### Implementation inspection

`run_stage_a.py`, `codec_bank()` implements

- Gaussian standard deviation 4 pixels.
- Normalized 25×25 separable kernel.
- Reflection padding of 12 pixels.
- Stride-eight decimation starting at index zero.
- Bicubic interpolation with `align_corners=False`.
- Clipping to the RGB range.

The Gaussian coefficient expression is correct.

### Independent CPU border and sampling test

I reconstructed all 256 displacement/phase combinations for each of four DEV images using an independently expressed stride-eight convolution.

| Diagnostic | Result |
|---|---:|
| Maximum absolute right RGB MSE discrepancy against raw CSV | `1.1606352805920706e-08` |
| Maximum change in used reconstruction pixels when replacing reflection with zero padding | **0.0** |
| Aligned reconstruction discrepancy at matching lattice phase | **0.0** |
| Four-pixel phase-offset reconstruction MSE across the four examples | `6.72e-05` to `1.77e-04` |

This directly excludes the Gaussian padding implementation as the explanation for the observed interaction in the tested cases.

### Physical explanation

The specified Gaussian is not an ideal band-limiting filter.

At the decimated Nyquist frequency \(\omega=\pi/8\), the actual normalized discrete kernel retains amplitude

\[
|H(\pi/8)|=0.29076069552143624.
\]

Consequently, meaningful energy remains near and beyond the new Nyquist boundary. Bicubic reconstruction additionally introduces phase-dependent interpolation error.

The `align_corners=False` convention places reconstructed sampling centers at a common half-pixel-based offset. This affects the interpolation convention, but both views use the same convention. The relative lattice dependence survives.

**Finding: genuine sampling and interpolation effects explain the failed control. No indexing or border bug was identified.**

A stronger low-pass filter could produce a different control result, but that would change the registered control. It would leave the communication failures unresolved.

---

## 3.4 Coordinate, phase-sign and leakage audit

### Stage A

From `run_stage_a.py` and `stereo.py`:

| Operation | Verified implementation |
|---|---|
| Left origin | \(X_0-32-a\) |
| Right origin | \(X_0-32-a+d-k\) |
| Left extraction | \(32+a\) |
| Right extraction after halo removal | \(32+a+k\) |
| Right physical coordinate | \(X_0+d+v\) |
| ZNCC correspondence | \(v=u-d\) |
| RAFT disparity | Negative horizontal flow |

The origin and extraction terms cancel correctly.

The ZNCC halo supports the full search range and all 9×9 windows. The residual covariance and linearized-error gathering coordinates also use the correct disparity direction.

### Stage B/C

`prepare.py`, `pvq.py` and `evaluate.py` implement the correct relationships.

- The sender shifts the right input origin earlier by \(k\).
- RGB reconstruction removes the shift by gathering at \(x+k\).
- Direct latent disparity adds \(k\) after converting latent displacement to pixels.
- Predictive latent warping samples the decoded left reference at \(x+d/8\).
- All real-scene codecs add the decoded multiple-of-eight offset \(D_0\).

### Independent source-only verification

I independently implemented a double-precision source RGB ZNCC estimator.

| Verification | Result |
|---|---:|
| Synthetic rounded scalar discrepancies | **0/1,024** |
| Middlebury rounded scalar discrepancies | **0/64** |
| Middlebury coarse-offset discrepancies | **0/64** |
| Synthetic P versus diagnostic O packet differences | **0** |

I also verified the real clean crops against their original development RGB coordinates.

`pvq.py:218` obtains the coarse offset from the cached `truth.npz` container. This naming and storage arrangement deserves scrutiny. The offset itself is derived from original RGB, and all 64 values independently reproduced without GT disparity.

GT enters eligibility, masks, calibration and the diagnostic oracle. I found no GT-derived phase or disparity entering deployable P or D.

**Coordinate/sign audit: PASS.**

**Deployable GT leakage audit: PASS, subject to the declared GT-based evaluation eligibility.**

---

## 3.5 Stage B — Actual-bit synthetic communication

Each of the 128 physical images was independently aggregated across its eight translations. The resulting image means were averaged equally.

### Overall disparity MSE

| Method | 256 | 512 | 1,024 |
|---|---:|---:|---:|
| P, best decoder | **41.033** | **58.959** | **51.761** |
| D/field/raw | 0 | 0 | 0 |
| D/raft/raw | 6.115 | 1.383 | 2.052 |
| D/direct/raw | 55.733 | 35.427 | 30.787 |
| J/raft/cal | 58.675 | 43.799 | 30.610 |
| Best matched U/S | 57.218 | 53.767 | 65.171 |

### Relative gains and independent 10,000-image bootstrap

Each entry gives P's percentage gain, 95% interval and image wins.

| Comparator | 256 bits | 512 bits | 1,024 bits |
|---|---|---|---|
| D/field/raw | Undefined, zero baseline | Undefined | Undefined |
| D/raft/raw | −571.02 [−2072.27, −208.12], 4/128 | −4162.68 [−5867.10, −2870.09], 4/128 | −2422.56 [−4783.79, −1303.30], 1/128 |
| D/direct/raw | +26.38 [4.30, 43.16], 81/128 | −66.42 [−140.12, −13.63], 57/128 | −68.13 [−109.78, −36.89], 29/128 |
| J/raft/cal | +30.07 [11.20, 45.29], 94/128 | −34.61 [−86.87, 3.65], 69/128 | −69.10 [−107.23, −38.80], 21/128 |
| Matched | +28.29 [8.83, 45.04], 92/128 | −9.66 [−39.64, 14.78], 67/128 | +20.58 [−0.38, 37.68], 56/128 |

The synthetic translations make D's transmitted six-bit scalar particularly effective. The scalar directly specifies the entire translation.

P does demonstrate a phase benefit against some independent coding alternatives, especially at 256 bits. The strongest predictive baseline eliminates the synthetic communication advantage.

---

## 3.6 Stage C — Middlebury DEV8

### Overall non-occluded disparity MSE

All values are in px². Errors were pooled by valid-pixel count within physical scene, followed by equal scene averaging.

| Method | 256 | 512 | 1,024 |
|---|---:|---:|---:|
| **P, best decoder** | **231.403** | **244.892** | **198.946** |
| P decoder | RAFT raw | Direct cal | Direct cal |
| D/field/raw | 81.854 | 81.854 | 81.854 |
| D/raft/raw | 83.762 | 86.839 | 93.455 |
| D/direct/raw | 117.857 | 112.874 | 99.136 |
| J/raft/cal | 108.652 | 112.231 | 116.699 |
| Best matched U/S | 239.636 | 226.352 | 233.196 |
| Diagnostic O, best decoder | 234.556 | 230.310 | 175.368 |

The predictive field is unchanged across budgets because all selected predictive layouts use the same six-bit source-estimated scalar.

### Per-scene primary reconstruction

| Physical scene | P 256 | P 512 | P 1,024 | D field | P gain 256 / 512 / 1,024 |
|---|---:|---:|---:|---:|---|
| Adirondack | 475.91 | 173.37 | 117.24 | 46.39 | −925.92 / −273.73 / −152.74% |
| ArtL | 96.67 | 117.97 | 118.56 | 97.62 | +0.98 / −20.84 / −21.45% |
| Jadeplant | 565.46 | 984.81 | 774.35 | 115.21 | −390.81 / −754.79 / −572.12% |
| Motorcycle | 166.58 | 163.06 | 137.69 | 87.78 | −89.77 / −85.75 / −56.86% |
| Piano | 56.38 | 68.36 | 58.40 | 26.49 | −112.86 / −158.12 / −120.50% |
| Pipes | 293.99 | 251.59 | 219.70 | 213.98 | −37.39 / −17.57 / −2.67% |
| Playtable | 57.79 | 128.25 | 109.51 | 50.68 | −14.03 / −153.06 / −116.10% |
| Shelves | 138.44 | 71.75 | 56.11 | 16.68 | −729.83 / −330.05 / −236.29% |

### Paired scene bootstrap

I used 10,000 paired resamples of eight physical scenes with seed 61, preserving comparator identity within each comparison.

| Bits | Comparator | Gain | 95% bootstrap CI | Wins |
|---:|---|---:|---:|---:|
| 256 | D/field/raw | **−182.70%** | [−425.40, −48.00] | 1/8 |
| 256 | D/raft/raw | −176.26% | [−405.32, −44.46] | 0/8 |
| 256 | D/direct/raw | −96.34% | [−211.64, −8.70] | 3/8 |
| 256 | J/raft/cal | −112.98% | [−238.27, −37.05] | 1/8 |
| 256 | Matched S/raft/cal | +3.44% | [−79.84, 34.78] | 3/8 |
| 512 | D/field/raw | **−199.18%** | [−488.13, −45.39] | 0/8 |
| 512 | D/raft/raw | −182.01% | [−464.39, −34.57] | 0/8 |
| 512 | D/direct/raw | −116.96% | [−271.93, −17.06] | 1/8 |
| 512 | J/raft/cal | −118.20% | [−199.68, −41.23] | 0/8 |
| 512 | Matched S/raft/cal | −8.19% | [−55.58, 2.70] | 2/8 |
| 1,024 | D/field/raw | **−143.05%** | [−363.80, −26.45] | 0/8 |
| 1,024 | D/raft/raw | −112.88% | [−351.67, 2.45] | 1/8 |
| 1,024 | D/direct/raw | −100.68% | [−272.58, −7.86] | 2/8 |
| 1,024 | J/raft/cal | −70.48% | [−138.50, −13.42] | 0/8 |
| 1,024 | Matched S/direct/cal | **+14.69%** | [4.37, 23.49] | 5/8 |

The final matched result clears the gain and lower-confidence-bound thresholds at one rate. It still misses the six-scene requirement.

**G7 and G8 fail decisively.**

---

## 3.7 G6 — Forensic decomposition of 16 unmatched cells

I independently applied the per-view 5% RGB/latent MSE and 0.01 LPIPS thresholds.

| Comparator | Stage B unmatched | Stage C unmatched | Total |
|---|---:|---:|---:|
| D | 3 | 3 | 6 |
| J | 3 | 3 | 6 |
| U | 2 | 2 | 4 |
| S | 0 | 0 | 0 |
| **Total** | **8** | **8** | **16** |

### Genuine codec-quality differences

The following values are P relative to the corresponding comparator on Middlebury.

| Bits | P vs D right RGB MSE | LPIPS difference | P vs J right RGB MSE | LPIPS difference |
|---:|---:|---:|---:|---:|
| 256 | +42.15% | +0.07612 | +8.54% | +0.07072 |
| 512 | +32.65% | +0.08174 | +5.95% | +0.06069 |
| 1,024 | +36.99% | +0.05147 | +4.73% | +0.02711 |

D has substantially superior right-view fidelity at every real rate. J's perceptual advantage is also substantial, although its RGB MSE advantage is smaller and falls within tolerance at 1,024 bits.

These differences survive removing the aligned latent comparison.

### P versus U — interpolation confounder

| Stage | Bits | P native R MSE | P aligned R MSE | Native difference vs U | Aligned difference vs U |
|---|---:|---:|---:|---:|---:|
| B | 256 | 11.8625 | 12.3084 | +0.04% | +3.80% |
| B | 512 | 10.5486 | 11.7018 | +0.05% | **+10.99%** |
| B | 1,024 | 8.5494 | 10.8111 | −0.18% | **+26.22%** |
| C | 256 | 10.5485 | 10.7537 | +0.48% | +2.44% |
| C | 512 | 9.3926 | 10.0729 | +0.60% | **+7.89%** |
| C | 1,024 | 7.5914 | 9.0427 | +0.51% | **+19.72%** |

All four U mismatches arise exclusively from aligned right-latent MSE.

I additionally reconstructed the latent alignment directly from saved received and original phase-specific latents. Let \(W_k\) denote the bilinear correction.

\[
W_k\hat z_k-z_0 =
(W_kz_k-z_0)+W_k(\hat z_k-z_k).
\]

The clean, unquantized phase-reference discrepancy alone has MSE

- Stage B — **5.685424**
- Stage C — **3.783337**

This contains both bilinear resampling error and genuine representation changes induced by shifting the encoder's sampling lattice.

The aligned metric therefore mixes quantization quality with representation alignment. The native metric establishes that P and U have very similar quantization distortion.

Changing to native R would reduce the unmatched count from 16 to 12. The strongest matched comparison would then give approximately

| Bits | Gain with native-R matching |
|---:|---:|
| 256 | +3.44% |
| 512 | −26.74% |
| 1,024 | +4.74% |

**G6 still fails. The communication verdict remains negative.**

---

## 3.8 Additional P1 robustness checks

### Reflected right-image boundary

`evaluate.py:42–44` supplies the last \(k\) missing pixels using reflection of received pixels. The extreme ZNCC search candidates can therefore touch reconstructed boundary content.

I excluded the final seven scored columns and refitted the leave-scene-out calibration from cached prediction maps.

| Bits | P best restricted MSE | D/RAFT raw restricted MSE |
|---:|---:|---:|
| 256 | 229.33 | 82.66 |
| 512 | 242.84 | 85.44 |
| 1,024 | 197.44 | 92.65 |

The edge exclusion does not materially change the gap.

### Extremely favorable decoder selection

As an intentionally optimistic diagnostic, I allowed P to choose its best decoder separately for each scene using the realized GT errors.

| Bits | Optimistic P MSE | D field MSE |
|---:|---:|---:|
| 256 | 157.91 | 81.85 |
| 512 | 140.50 | 81.85 |
| 1,024 | 115.55 | 81.85 |

Even this nondeployable advantage fails to defeat D.

### Remaining caveats

- Stage-C selection uses GT eligibility, restricting the population to searchable, sufficiently visible windows.
- Crop overlap, especially in ArtL, limits independent spatial coverage.
- Eight physical scenes provide limited bootstrap resolution.
- Decoder selection on aggregate DEV results introduces selection optimism.
- The predictive allocation search is restricted to its registered candidate grid.
- Tight-crop RAFT reconstruction uses an additional same-phase context for the final columns.
- Four-image precision checks support average numerical stability without establishing full-dataset FP32 equivalence.

### R6-P1 gate disposition

| Gate | Independent verdict |
|---|---|
| G1 — Harmonic generalization | FAIL |
| G2 — Modulation | PASS |
| G3 — Physical phase tracking | PASS |
| G4 — Strict covariance prediction | FAIL |
| G5 — Controls | FAIL |
| G6 — Monocular matching | FAIL |
| G7 — Equal-bit gain | FAIL |
| G8 — Scene reliability | FAIL |

**No identified correction can reasonably overturn the R6-P1 KILL verdict under the registered protocol.**

---

# 4. R6-P2 — Receiver-directed pose observability

## 4.1 Raw-data integrity

| Artifact | Rows |
|---|---:|
| Stage-A instances | 1,260,000 |
| Stage-A angle sweep | 14 |
| Allocation trials | 147,000 |
| Primary registration records | 55,800 |
| Fixed-source registration records | 111,600 |
| Per-trajectory records | 1,860 |

All expected combinations were present. Numeric fields were finite, and the checked episode keys were unique.

The primary experiment has 300 episodes from 150 distinct current source frames. The fixed-source experiment contains 150 source frames with four map variants, giving 600 registrations.

The two tables share 150 episodes. They should not be treated as 900 independent registrations.

## 4.2 Stage A — Independent 10,000-instance reconstruction

I calculated posterior translation RMS as

\[
\mathrm{RMS}=\sqrt{\frac{1}{10000}\sum_i \mathrm{risk}_{i,\mathrm{cm}^2}}.
\]

### Complete RMS table in centimeters

| Method | Index bits | 256 | 512 | 1,024 |
|---|---:|---:|---:|---:|
| Uniform | 0 | 4.7330 | 4.1691 | 3.5782 |
| SourceOpt | 0 | 4.1475 | 3.4962 | 2.9346 |
| Oracle | 0 | 3.6188 | 3.1143 | 2.6745 |
| V | 6 | 3.8375 | 3.2511 | 2.7509 |
| V | 9 | 3.8323 | 3.2499 | 2.7503 |
| V | 12 | 3.8309 | 3.2493 | 2.7503 |
| U | 6 | 3.8528 | 3.2566 | 2.7516 |
| U | 9 | 3.8492 | 3.2555 | 2.7516 |
| U | 12 | 3.8490 | 3.2554 | 2.7514 |
| Policy | 6 | 3.7525 | 3.2055 | 2.7383 |
| Policy | 9 | 3.7243 | 3.1775 | 2.7165 |
| Policy | 12 | 3.7202 | 3.1716 | 2.7063 |
| Scalar | 6 | 3.8780 | 3.2408 | 2.7201 |
| Scalar | 9 | 3.8780 | 3.2407 | 2.7201 |
| Scalar | 12 | 3.8779 | 3.2407 | 2.7201 |
| Shuffled U | 6 | 3.8965 | 3.2753 | 2.7546 |
| Shuffled U | 9 | 3.8949 | 3.2749 | 2.7550 |
| Shuffled U | 12 | 3.8948 | 3.2748 | 2.7550 |
| Shuffled V | 6 | 3.8955 | 3.2769 | 2.7558 |
| Shuffled V | 9 | 3.8937 | 3.2759 | 2.7563 |
| Shuffled V | 12 | 3.8969 | 3.2768 | 2.7564 |

The Stage-A policy codebook outperforms the directional methods at every matched index rate and total budget.

### Regime breakdown

Each cell contains 2,000 instances.

| Budget | Regime | SourceOpt | Oracle | V12 | U12 | Policy12 |
|---:|---|---:|---:|---:|---:|---:|
| 256 | Single | 3.711 | 3.096 | 3.348 | 3.350 | 3.164 |
| 256 | Multiple | 4.134 | 3.386 | 3.621 | 3.722 | 3.530 |
| 256 | Scale | 3.503 | 2.985 | 3.210 | 3.211 | 3.074 |
| 256 | Coupling | 5.535 | 5.154 | 5.343 | 5.338 | 5.284 |
| 256 | Correlation | 3.498 | 2.991 | 3.194 | 3.194 | 3.059 |
| 512 | Single | 2.978 | 2.565 | 2.686 | 2.686 | 2.600 |
| 512 | Multiple | 3.182 | 2.705 | 2.818 | 2.857 | 2.756 |
| 512 | Scale | 2.875 | 2.491 | 2.600 | 2.602 | 2.545 |
| 512 | Coupling | 5.058 | 4.706 | 4.911 | 4.908 | 4.798 |
| 512 | Correlation | 2.877 | 2.500 | 2.599 | 2.599 | 2.537 |
| 1,024 | Single | 2.400 | 2.124 | 2.165 | 2.165 | 2.143 |
| 1,024 | Multiple | 2.511 | 2.222 | 2.263 | 2.274 | 2.244 |
| 1,024 | Scale | 2.337 | 2.067 | 2.105 | 2.105 | 2.097 |
| 1,024 | Coupling | 4.479 | 4.211 | 4.372 | 4.370 | 4.266 |
| 1,024 | Correlation | 2.340 | 2.077 | 2.113 | 2.113 | 2.097 |

### Controlled orientation law

I recomputed \(\cos^2\theta\) from the recorded angles, independently of the stored cosine column.

| Angle | Projected information | Sample RMSE, cm |
|---:|---:|---:|
| 0° | 43.750 | 1.767 |
| 15° | 40.819 | 1.795 |
| 30° | 32.813 | 1.891 |
| 45° | 21.875 | 2.106 |
| 60° | 10.938 | 2.582 |
| 75° | 2.931 | 3.701 |
| 90° | 0.000 | 5.136 |

The independent OLS result in both unit systems is

\[
\Delta I_{\rm weak}=43.75\cos^2\theta-1.379\times10^{-15},
\qquad R^2=\mathbf{1.0}.
\]

**G0 passes.**

This is a valid controlled mathematical check. The rank-one construction also makes the orientation law essentially analytical. Its success alone provides little evidence for nonlinear ICP gains.

---

## 4.3 Stage B — Primary registration reconstruction

### Translation, rotation, failures and frozen registrations

| Bits | Method | Translation cm | Rotation ° | Failure | Frozen |
|---:|---|---:|---:|---:|---:|
| 256 | Uniform | 4.422 | 2.617 | 4.67% | 2.33% |
| 256 | SourceOpt | **4.034** | 2.908 | 4.33% | 2.33% |
| 256 | SharedHist / Oracle | 4.714 | 3.115 | 9.67% | 6.00% |
| 256 | V12 | 4.256 | 3.032 | 6.00% | 4.00% |
| 256 | U12 | 4.267 | 2.972 | 7.33% | 4.33% |
| 256 | Policy12 | 4.529 | 3.334 | 11.67% | 7.67% |
| 512 | Uniform | 4.453 | 2.331 | 2.67% | 0.00% |
| 512 | SourceOpt | **3.732** | 2.618 | 2.67% | 0.33% |
| 512 | SharedHist / Oracle | 4.052 | 2.668 | 4.33% | 1.67% |
| 512 | V12 | 4.031 | 2.816 | 2.00% | 0.33% |
| 512 | U12 | 4.074 | 2.646 | 3.00% | 0.33% |
| 512 | Policy12 | 4.442 | 2.627 | 6.33% | 2.00% |
| 1,024 | Uniform | 3.554 | 1.902 | 1.33% | 0.00% |
| 1,024 | SourceOpt | 3.548 | 2.272 | 2.33% | 0.00% |
| 1,024 | SharedHist / Oracle | **3.393** | 2.216 | 2.00% | 0.00% |
| 1,024 | V12 | 3.614 | 2.323 | 1.67% | 0.00% |
| 1,024 | U12 | 3.694 | 2.393 | 2.67% | 0.00% |
| 1,024 | Policy12 | 3.515 | 2.360 | 2.00% | 0.00% |

### All directional gains against the strongest zero-feedback comparator

Each entry gives gain and held-out trajectory wins.

| Method | 256 | 512 | 1,024 |
|---|---|---|---|
| V6 | −6.958%, 1/5 | −4.448%, 1/5 | −4.199%, 2/5 |
| V9 | −10.306%, 1/5 | −8.972%, 1/5 | −7.072%, 1/5 |
| V12 | −5.511%, 2/5 | −8.023%, 2/5 | −6.501%, 1/5 |
| U6 | −7.334%, 1/5 | −4.556%, 1/5 | −3.173%, 2/5 |
| U9 | −7.713%, 2/5 | −7.641%, 1/5 | −4.345%, 1/5 |
| U12 | −5.773%, 1/5 | −9.182%, 1/5 | −8.866%, 1/5 |

**All 18 directional comparisons lose.**

The best observed directional gain is −3.1729381020750846%.

### Per-trajectory U12 reconstruction

Entries show best zero-feedback RMSE → U12 RMSE, in centimeters.

| Held-out trajectory | 256 | 512 | 1,024 |
|---|---|---|---|
| fr1 desk | 4.256 → 4.672 | 4.164 → 4.429 | 3.648 → 3.673 |
| fr1 desk2 | 4.072 → 4.659 | 4.644 → 4.934 | 4.555 → 5.185 |
| fr1 room | 5.081 → 4.638 | 4.073 → 4.697 | 3.204 → 3.730 |
| fr2 xyz | 2.815 → 3.526 | 2.540 → 2.485 | 2.211 → 2.166 |
| fr3 office | 3.596 → 3.680 | 2.774 → 3.287 | 2.890 → 3.040 |

The best pooled zero-feedback family is fixed across trajectories for the win calculation, consistent with the report.

### Trajectory-clustered bootstrap

I reconstructed 10,000 paired draws of five complete trajectories with seed 129. Within each draw, the zero-feedback family was re-minimized over Uniform, SourceOpt and SharedHist.

| Bits | Method | Gain | 95% CI | Wins |
|---:|---|---:|---:|---:|
| 256 | U12 | −5.773% | [−16.164, 3.813] | 1/5 |
| 512 | U12 | −9.182% | [−14.331, −4.802] | 1/5 |
| 1,024 | U12 | −8.866% | [−13.977, −1.163] | 1/5 |
| 256 | V12 | −5.511% | [−20.799, 6.026] | 2/5 |
| 512 | V12 | −8.023% | [−18.802, −0.363] | 2/5 |
| 1,024 | V12 | −6.501% | [−13.101, 1.306] | 1/5 |

G3, G6 and G8 all fail independently.

---

## 4.4 Fixed-source intervention

The 600 fixed-source observations comprise four distinct receiver map histories for each of 150 source frames. The source geometry and initial perturbation remain fixed within each group.

I verified that every group contains four distinct receiver information traces.

| Bits | Method | Translation cm | Rotation ° | Failure |
|---:|---|---:|---:|---:|
| 256 | Uniform | **3.989** | 2.431 | 4.67% |
| 256 | SourceOpt | 4.036 | 3.082 | 4.50% |
| 256 | Oracle | 4.724 | 2.825 | 9.83% |
| 256 | V12 | 4.386 | 2.925 | 6.50% |
| 256 | U12 | 4.295 | 2.958 | 7.00% |
| 512 | SourceOpt | **3.772** | 2.606 | 2.83% |
| 512 | Oracle | 4.147 | 2.767 | 4.67% |
| 512 | V12 | 4.091 | 2.657 | 3.17% |
| 512 | U12 | 3.948 | 2.639 | 2.17% |
| 1,024 | SourceOpt | 3.421 | 2.129 | 1.33% |
| 1,024 | Oracle | 3.327 | 2.162 | 1.17% |
| 1,024 | V12 | 3.283 | 2.172 | 1.17% |
| 1,024 | U12 | **3.266** | 2.229 | 1.50% |

### Independent fixed-source uncertainty analysis

| Bits | U12 gain | 95% trajectory CI | Wins |
|---:|---:|---:|---:|
| 256 | −7.677% | [−17.509, −4.590] | 1/5 |
| 512 | −4.677% | [−8.820, −1.239] | 1/5 |
| 1,024 | +1.830% | [−6.981, 7.278] | 4/5 |

The 1,024-bit result is an interesting weak positive observation. Its magnitude and uncertainty fall well short of confirmation requirements.

---

# 5. Critical P2 forensic investigation

## 5.1 Why does Oracle-FullRx lose to SourceOpt?

### Finding A — The coordinate frame and Jacobian are correct

I inspected `tum.py:62–115`, `common.py:22–30` and `tum.py:139–171`.

The implementation uses the initial camera frame as the common coordinate system.

For a historical camera point \(q\),

\[
q_{\mathrm{initial}} =
R_{\mathrm{initial}}^\top
(R_{\mathrm{history}}q+t_{\mathrm{history}}-t_{\mathrm{initial}}).
\]

The code implements the equivalent row-vector convention.

The target rotation and translation use the same coordinate frame. Normal transformations correctly omit translations.

For a left-multiplicative perturbation of a point \(p\), the point-to-plane differential is

\[
\delta r=(p\times n)^\top\delta\omega+n^\top\delta t.
\]

`common.rows()` implements the dimensionless form correctly. The ICP update applies the corresponding rotation to both the current rotation and translation estimate.

I found no cross-product sign error, mistaken inverse rotation, world-camera mismatch or erroneous translation scaling.

### Finding B — The greedy calculation is mathematically correct for its stated proxy

The implementation scores candidates using

\[
\Delta_t(j)=
\frac{\|(Sj^\top)_t\|^2}{1+jSj^\top},
\qquad S=H^{-1}.
\]

The rank-one update in `common.py:75–101` correctly implements this objective.

I independently checked the greedy choices using explicit inversion of every candidate's augmented information matrix for 30 sampled primary episodes and all 42 selection steps.

**All 1,260 independently checked greedy decisions agreed.**

The remaining issue is the validity of the objective as a predictor of actual ICP performance.

The proxy assumes:

- Locally valid linearization.
- Useful point-to-plane candidate information.
- Correspondences compatible with the source geometry.
- A fixed independent residual noise model.
- A map information prior whose strength is represented by the chosen weighting.

Real ICP recomputes correspondences, encounters missing geometry, applies Huber weighting and may freeze under insufficient matches. The greedy objective does not explicitly model those events.

In particular, the map information matrix serves the selection policy. The ICP solver itself uses identity damping instead of incorporating the complete history information matrix as the same Bayesian prior.

**Oracle-FullRx is an oracle for access to the registered information proxy. Its realized ICP error has no guaranteed upper-bound property.**

---

## 5.2 Layout allocation — A genuine confounder, quantitatively resolved

The relevant implementation is `run_stage_b.py:91–105`.

```python
for name in (UNIFORM, SOURCE, HIST):
    design, n = lookup[name, f]
    ...
if b == 0:
    add(ORACLE, 0, B, 0, n, replay[i], 'full covariance')
```

The Oracle call inherits `n` from the last iteration, which is `HIST`.

This is fragile implementation practice. In the current loop order, it produces the SharedHist-optimized layout, consistent with the fact that both policies use the same ordered selection.

### Actual allocation

| Bits | Oracle / SharedHist | SourceOpt | U12 |
|---:|---|---|---|
| 256 | 10×9+0, all folds | 10×9+0 in 3 folds, 9×11+7 in 2 | 9×10+2 |
| 512 | 21×8+2 in 4 folds, 19×10+12 in 1 | 18×12+2, all folds | 18×11+6 in 4 folds, 17×12+16 in 1 |
| 1,024 | 41×8+34 | 41×8+34, 42×8+10 or 38×10+30 | 40×9+4 |

I reconstructed allocation optimization from all 147,000 trials. All 180 design/layout choices per unit system agreed with the four-training-trajectory minima.

SourceOpt selected:

- Source-risk at 256 bits in every fold.
- Source-risk at 512 bits in every fold.
- Expected-history at 1,024 bits in every fold.

Thus the particularly strong 256- and 512-bit SourceOpt results do not depend on acknowledged receiver-private history.

### Exact matched-layout intervention

I selected the Oracle's greedy ordering at SourceOpt's exact held-out point count, forward capacity and depth refinement layout. This was verified against the saved allocation trials and separately replayed using development geometry.

| Bits | SourceOpt | Original Oracle | Matched Oracle | Original G1 | Matched G1 |
|---:|---:|---:|---:|---:|---:|
| 256 | 4.0338 | 4.7139 | **4.8040** | −16.859% | **−19.094%** |
| 512 | 3.7318 | 4.0518 | **4.2959** | −8.574% | **−15.116%** |
| 1,024 | 3.5478 | 3.3931 | **3.5078** | +4.361% | **+1.128%** |

Matching layout makes the Oracle losses larger at the two lower budgets.

If SharedHist is also assigned this matched layout when calculating G3, U12 gains become

- 256 — **−5.773%**
- 512 — **−9.182%**
- 1,024 — **−5.307%**

No primary sign reversal occurs.

Even excluding the acknowledged-history comparator entirely produces U12 gains of −5.773%, −9.182% and −4.119%.

### Additional U12 layout sensitivity

I replayed every eligible U12 point count at the two lower budgets.

| Bits | Points | Translation RMSE |
|---:|---:|---:|
| 256 | 9 | 4.2667 |
| 512 | 17 | 4.0194 |
| 512 | 18 | 4.0896 |
| 512 | 19 | 4.0987 |
| 512 | 20 | 4.0878 |

Even the retrospectively best fixed 512-bit U12 layout remains worse than SourceOpt's 3.7318 cm.

**Conclusion: layout differences matter, but they do not explain away G1 or G3.**

---

## 5.3 Worst ten jointly losing registration episodes

I ranked the low-budget primary episodes by the smaller of the two excess translation errors

\[
\min(e_{\rm Oracle}-e_{\rm Source},
     e_{\rm U12}-e_{\rm Source}),
\]

retaining the worst occurrence of each distinct episode. This selects cases where both receiver-directed policies perform poorly.

All errors below are centimeters.

| Episode | Trajectory | Bits | SourceOpt | Oracle | U12 | Matched Oracle | Erasure |
|---:|---|---:|---:|---:|---:|---:|---:|
| 75 | desk | 256 | 4.263 | 13.437 | 14.064 | 13.437 | 42.2% |
| 495 | xyz | 512 | 0.917 | 6.808 | 7.997 | 8.651 | 39.1% |
| 40 | desk | 256 | 1.699 | 9.927 | 7.084 | 9.927 | 39.6% |
| 30 | desk | 512 | 9.917 | 14.735 | 14.748 | 16.983 | 37.0% |
| 275 | desk2 | 512 | 0.369 | 4.940 | 4.905 | 1.093 | 37.5% |
| 680 | office | 256 | 2.187 | 8.480 | 6.705 | 8.480 | 43.8% |
| 440 | room | 256 | 0.406 | 4.419 | 6.664 | 2.040 | 40.1% |
| 719 | office | 512 | 1.265 | 4.993 | 6.722 | 5.046 | 40.6% |
| 490 | xyz | 256 | 2.152 | 5.747 | 7.087 | 5.747 | 49.0% |
| 55 | desk | 512 | 1.959 | 5.509 | 7.676 | 4.571 | 35.9% |

**None of these ten Oracle or U12 estimates froze.**

The largest individual losses additionally include:

| Episode | Bits | SourceOpt | Oracle | U12 | Observation |
|---:|---:|---:|---:|---:|---|
| 30 | 256 | 2.367 | **21.594** | 2.592 | Oracle retained 10 final matches |
| 615 | 256 | 1.375 | **18.387** | 3.912 | Oracle retained 10 final matches |
| 495 | 256 | 0.865 | 4.244 | **12.432** | U12 retained all nine points |

The primary low-budget tables contain 221 episode-budget pairs where both Oracle and U12 lose to SourceOpt.

These losses include substantial registration drift even with abundant accepted correspondences.

---

## 5.4 Map coverage, leverage and wrong-correspondence investigation

I replayed all 300 primary episodes from the allowlisted TUM depth frames and official historical poses, retaining the registered point selection and packet decoding.

The replay exactly reproduced the logged translation errors of Oracle, SourceOpt and U12 across all three budgets.

### Geometric diagnostics

The following measures were computed before or independently of the ICP solution.

| Bits | Method | Initial nearest-neighbor miss >18 cm | GT-aligned map miss >18 cm | Mean whitened row norm | Predicted posterior trace |
|---:|---|---:|---:|---:|---:|
| 256 | Oracle | **9.97%** | **8.07%** | 2.700 | **0.2756** |
| 256 | SourceOpt | 5.75% | 4.50% | 2.454 | 0.3123 |
| 256 | U12 | 5.63% | 4.67% | 2.441 | 0.3259 |
| 512 | Oracle | **7.89%** | **6.56%** | 2.665 | **0.1837** |
| 512 | SourceOpt | 6.15% | 5.06% | 2.558 | 0.2087 |
| 512 | U12 | 6.19% | 5.10% | 2.552 | 0.2121 |
| 1,024 | Oracle | 6.47% | 5.33% | 2.657 | 0.1229 |
| 1,024 | SourceOpt | 6.40% | 5.23% | 2.654 | 0.1260 |

The Oracle selects higher-leverage measurements at 256 and 512 bits. Its linearized posterior trace improves, while actual registration deteriorates.

At 256 bits its selected points encounter nearly twice the GT-aligned missing-map rate of SourceOpt.

These observations support the proposed missing-geometry and correspondence explanation. The nearest-neighbor diagnostics cannot uniquely distinguish surface ambiguity, occlusion and erroneous correspondence.

### Separating tile erasures from ICP limitations

I performed an additional counterfactual replay using the same four historical views, restoring every erased tile while keeping all original selected packets unchanged.

This is a post-hoc diagnostic outside the registered scoring protocol.

| Bits | Method | Original RMSE | All tiles restored |
|---:|---|---:|---:|
| 256 | Oracle | 4.714 | **4.455** |
| 256 | SourceOpt | 4.034 | **3.936** |
| 256 | U12 | 4.267 | 4.052 |
| 512 | Oracle | 4.052 | **4.062** |
| 512 | SourceOpt | 3.732 | **3.753** |
| 512 | U12 | 4.074 | 3.647 |

Oracle still loses at both budgets.

The 512-bit U12 counterfactual becomes slightly favorable, approximately 2.84%, which remains below the required 10%. This intervention also changes the receiver map regime.

### Frozen registrations are insufficient to explain the losses

At 256 bits, the total Oracle-minus-SourceOpt squared-error sum is approximately 1,784.66 cm². Restricting to pairs where neither method froze gives 1,889.52 cm².

At 512 bits the corresponding values are 747.16 and 913.18 cm².

The excess remains substantial after excluding frozen fits.

**Diagnosis:** higher leverage, incomplete map coverage, nonlinear correspondence behavior and mismatch between the selection proxy and ICP jointly contribute. Tile erasure alone cannot account for the failure.

---

## 5.5 Is the `1/1000` map-history weighting responsible?

`tum.py:100–107` accumulates retained whitened Jacobian information with weight \(1/1000\).

This produces a valid positive-definite information matrix. The factor is a heuristic effective-sample-size assumption for correlated dense depth pixels.

Its precise statistical calibration is unestablished.

I replayed the Oracle on all 300 primary episodes with different information-weight multipliers, retaining the original Oracle layouts.

| Weight relative to registered value | 256 cm | 512 cm | 1,024 cm |
|---:|---:|---:|---:|
| 0× | 3.935 | 3.845 | 3.627 |
| 0.1× | 4.370 | 4.076 | 3.406 |
| 0.5× | 4.609 | 4.152 | 3.548 |
| **1×** | **4.714** | **4.052** | **3.393** |
| 2× | 4.476 | 4.067 | 3.602 |
| 10× | 4.531 | 4.351 | 4.635 |
| SourceOpt reference | 4.034 | 3.732 | 3.548 |

Removing history entirely modestly improves the 256-bit result. It gives roughly a 2.45% improvement over SourceOpt under the retained layout, far below G1's 15%.

I additionally incorporated depth-precision-dependent variance into Oracle selection as a sensitivity check.

The resulting RMSE values were **4.741 / 4.218 / 3.390 cm**.

None of these alternatives clears G1.

The factor influences results meaningfully and should be disclosed as a modeling assumption. No tested correction rescues the experiment.

---

## 5.6 SharedHist equals Oracle — audit of the disclosure regime

The equality is intentional and mathematically explainable.

`episode()` constructs the same tile information contributions for both the actual receiver matrix and its acknowledged-history reconstruction.

```python
h = I + info[mask].sum(0)
ack = I + np.einsum('i,ijk->jk', mask.astype(float), info)
```

`run_stage_b.py:78–80` recomputes the acknowledged policy and checks equality of the selected ordering.

I independently confirmed:

- Receiver and ACK-reconstructed rounded matrices agree in the replayed primary episodes.
- Oracle and SharedHist numerical episode fields agree across both unit systems, all budgets and both evaluation regimes.
- Their translation, rotation, failure, lost and inlier results coincide.
- Both use the same SharedHist-optimized layout.

### Interpretation caveat

The ACK verification reconstructs two sums over the same underlying tile information and reception mask.

It establishes reproducibility under complete disclosure. It provides no independent demonstration that an actual communicating sender could reconstruct those reception events without acknowledgements.

The distinction matters because the full-ACK arm receives historical information outside the charged current update.

The unacknowledged expected-history arm instead uses

\[
0.5\times0.6=0.3
\]

as the marginal probability of any earlier view and tile being retained.

The independent median relative Frobenius covariance error is

\[
\boxed{6.1351602743512215\%}.
\]

This agrees with the reported 6.14%.

Consequently, the available results demonstrate that complete history disclosure eliminates the matrix-level information asymmetry. They also demonstrate that the sender can approximate the registered covariance reasonably closely without acknowledgements.

The stronger non-ACK result remains negative even when the full-disclosure competitor is excluded.

---

## 5.7 Meter-to-centimeter consistency and the original replay failure

### Original defect independently reproduced

I inspected `.cache/first_run/tum.py` and the retained original CSVs.

The earlier implementation used floating-point comparisons equivalent to

```python
abs(z - neighbor) < 0.045 * s
```

I independently reconstructed candidate masks from all 300 development depth frames.

| Check | Result |
|---|---:|
| Original m versus cm candidate-membership differences | **3,091** |
| Affected frames | **99** |
| Original maximum primary gain shift | **5.951823040232785 pp** |

The original failure is real and was preserved honestly.

### Correctness of the integer fix

The native depth factor is exactly 5,000 ticks per meter.

\[
0.045\ {\rm m}\times5000=225\ {\rm ticks}.
\]

Therefore,

```python
abs(raw - neighbor_raw) < 225
```

is the correct strict physical threshold. Exact 45 mm discontinuities are excluded consistently.

The corrected native range limits and depth quantization also use integer input ticks.

This is a legitimate numerical correction.

### Did eight-decimal rounding conceal a discrepancy?

I independently regenerated the unrounded geometry in both unit systems across all 750 distinct episode configurations.

| Dimensionless input | Maximum unrounded m/cm difference |
|---|---:|
| Receiver information \(H\) | `6.394884621840902e-14` |
| Candidate Jacobians \(J\) | `1.0480505352461478e-13` |
| Augmented training matrices | `1.1368683772161603e-13` |
| Expected-history matrix | `5.684341886080802e-14` |

After eight-decimal rounding, all these tensors matched exactly.

I additionally checked the selection consequences.

| Diagnostic | Changed episode orderings |
|---|---:|
| Oracle, rounded versus unrounded | **0/750** |
| U12, rounded versus unrounded | **0/750** |
| D-opt, rounded versus unrounded | **0/750** |
| Source-risk, rounded versus unrounded | **0/750** |
| Expected-history, rounded versus unrounded | **0/750** |
| Oracle, unrounded m versus cm | **0/750** |
| U12, unrounded m versus cm | **0/750** |

The U12 check included refitting the five directional codebooks from the corresponding unrounded training matrices.

### Final replay discrepancies

| Quantity | Maximum absolute shift |
|---|---:|
| Stage-A aggregate RMS | **0.0 cm** |
| Primary per-episode translation | `2.4513724383723456e-13 cm` |
| Fixed per-episode translation | `4.654054919228656e-13 cm` |
| Primary per-episode rotation | `1.474376176702208e-13°` |
| Fixed per-episode rotation | `1.9895196601282805e-13°` |
| Primary directional gain | `3.1086244689504383e-13 pp` |
| Fixed-source directional gain | `1.5543122344752192e-13 pp` |
| Feedback index changes | **0** |
| Point-count changes | **0** |
| Failure/frozen/inlier changes | **0** |

**G9 passes honestly.** The evidence does not support the hypothesis that rounding suppressed a substantive discrepancy.

The corrected run also introduced the expected-history competitor and Stage-A precision-aware Oracle selection. Those changes should remain disclosed when comparing the first and final experiments, since the two executions differ in more than the numerical threshold fix.

---

## 5.8 Further P2 implementation caveats

1. **Oracle layout dependency.** The Oracle point count is inherited from a preceding loop variable. It should be explicit in maintainable code. The present behavior matches the intended disclosure comparison.

2. **Oracle objective.** The greedy policy optimizes linearized posterior translation trace. ICP uses realized correspondences, finite updates and robust residuals. This distinction limits claims about fundamental receiver-information value.

3. **Policy codebook approximation.** `common.py:131–171` uses two training source draws and one accepted generalized Lloyd update. The policy baseline is finite and legitimate, with no guarantee of global optimality.

4. **G5 complexity.** The direction-versus-policy storage comparison is reasonable for these implementations. Latency and memory traffic were not measured.

5. **ACK assumptions.** SharedHist assumes exact prior reception disclosure and historical poses. It is an experimental disclosure control.

6. **Cross-budget convention.** Only G3 explicitly specifies the two-of-three rule. Applying that convention to other gates is an additional aggregation choice. The report discloses it. Requiring every budget would make G5 fail as well.

7. **Statistical independence.** Five trajectories provide limited cluster-bootstrap resolution. Desk and desk2 are separate runs in the same laboratory. The 24 augmentation masks per training episode generate additional matrices without additional independent environments.

8. **Source-normal availability.** Source normals are used for sender-side selection. ICP uses map normals and decoded point positions. No unsent current source normals were found in receiver registration.

9. **Stage-A interpretation.** The synthetic Oracle has true candidate geometry, while deployable methods use noisy estimated rows. Its synthetic advantage includes this additional information.

### R6-P2 gate disposition

| Gate | Independent verdict | Decisive evidence |
|---|---|---|
| G0 | PASS | \(R^2=1.000\) |
| G1 | FAIL | −16.859 / −8.574 / +4.361% |
| G2 | FAIL | Undefined / undefined / −98.534% |
| G3 | FAIL | −5.773 / −9.182 / −8.866% |
| G4 | FAIL | No positive primary gain to remove |
| G5 | PASS | U12 beats matched policy at two budgets |
| G6 | FAIL | 1/5 at every budget |
| G7 | FAIL | Failure increase at 256, rotation degradation at 1,024 |
| G8 | FAIL | All primary lower confidence bounds negative |
| G9 | PASS | Maximum shift \(3.109\times10^{-13}\) pp |

**No identified implementation or allocation correction can reasonably overturn the R6-P2 KILL verdict under this protocol.**

---

# 6. Data hygiene, communication and resource audit

## 6.1 Holdout integrity

I cross-referenced the Round 6 plan, prior independent audit's full protected-population list, current guards, source entry points and development manifest references.

| # | Locked population | Recorded unauthorized opens |
|---:|---|---:|
| 1 | CORD-V2-TEST100 | 0 |
| 2 | FUNSD-TE50 | 0 |
| 3 | FSDD-HOLD-2SPK | 0 |
| 4 | CLINC150-CONFIRM-TEST* | 0 |
| 5 | R2-P3 confirmation-seed experiment | 0 identified |
| 6 | BBH-SHUFF7-CONFIRM100 | 0 |
| 7 | BBH-ARITH2-CONFIRM100 | 0 |
| 8 | OSCD-RGB-CONFIRM10 | 0 |
| 9 | LEVIRCD256-CONFIRM2048 | 0 |
| 10 | CELEBA20K-CONFIRM2440 | 0 |
| 11 | CHARTQA-TBL-CONFIRM1508 | 0 |
| 12 | MIDD2014-Q-CONFIRM4 | 0 |
| 13 | OI-R6-CONFIRM128 | 0 |

### Guard evidence

| Log | Recorded entries | Violations |
|---|---:|---:|
| P1 guard | 26 | **0** |
| P2 final guard | 260 | **0** |
| P2 retained first-run guard | 55 | **0** |

### Development provenance

- All 256 OI FIT/DEV image hashes independently verified.
- All 256 OI FIT/DEV hashes are unique.
- Eight canonical Middlebury development scenes verified against RGB and disparity hashes.
- All 300 TUM depth hashes independently verified.
- All 300 TUM hashes are distinct.
- TUM nearest official GT poses verified during CPU replay.
- All 23 entries in P2's saved SHA-256 ledger verified.

### Provenance caveat

The TUM manifest contains the registered embedded identifier `08cb8f91d56a48f0`. Its actual serialized-file SHA-256 prefix is `f4f1397eeedd46a3`.

I could not establish the canonical serialization or generation procedure behind the embedded identifier. The underlying 300 depth payloads and their pose records verified successfully.

This is a metadata reproducibility caveat. It provides no evidence of holdout exposure.

### Guard limitations

- The OI development and confirmation images potentially reside under the same general image directory. Path-substring guards alone cannot identify arbitrary image filenames belonging to a fixed confirmation manifest.
- P2's `bbh-*-confirm100` string is treated as a literal substring. The broader `confirm` rule covers the intended names.
- P2 does not separately deny every Middlebury confirmation scene name. Its data-loading path is restricted to the TUM development manifest.
- Python audit hooks do not provide complete operating-system-level access telemetry.
- The R2-P3 protected population includes a synthetic confirmation experiment that cannot be comprehensively guarded by filename patterns.

The inspected source references and verified data paths support the zero-access conclusion within the available evidence.

**HOLDOUT_INTEGRITY: PASS — 0/13 recorded unauthorized populations accessed.**

All confirmation populations remain sealed.

---

## 6.2 P1 exact communication accounting

I inspected all 36 cached packet collections and independently unpacked their header, phase and predictive disparity fields.

| Check | Result |
|---|---:|
| Packet collections | 36/36 verified |
| Individual packets | 19,584/19,584 verified |
| SHA-256 mismatches | 0 |
| Packet-length violations | 0 |
| Header/phase discrepancies | 0 |
| Predictive scalar discrepancies | 0 |

### Representative real-scene allocations

| Bits | Codec | Header | Phase | Left/joint | Disparity | Right/residual | Total |
|---:|---|---:|---:|---:|---:|---:|---:|
| 256 | U | 4 | 0 | 126 | 0 | 126 | 256 |
| 256 | P/S/O | 4 | 3 | 124 | 0 | 125 | 256 |
| 256 | J | 4 | 0 | 252 | 0 | 0 | 256 |
| 256 | D | 4 | 0 | 158 | 6 | 88 | 256 |
| 512 | P/S/O | 4 | 3 | 252 | 0 | 253 | 512 |
| 512 | D | 4 | 0 | 318 | 6 | 184 | 512 |
| 1,024 | P/S/O | 4 | 3 | 508 | 0 | 509 | 1,024 |
| 1,024 | D | 4 | 0 | 638 | 6 | 376 | 1,024 |

Stage B has no scene-offset header. Stage A is an unquantized mechanism experiment with no transmitted packet budget.

**P1 bit ledger: PASS.**

---

## 6.3 P2 exact communication accounting

The actual raster contains 19,200 locations. Fifteen coordinate bits are required.

For Stage B, the verified forward cost is

\[
B_{\mathrm{fwd}}=
6+n(15+1+b_{\mathrm{depth}})+r.
\]

The six-bit count header is included in this forward quantity. Each positive feedback index consumes \(b+2\) reverse bits.

| Checked population | Rows | Violations |
|---|---:|---:|
| Stage-A instance ledger | 1,260,000 | 0 |
| Stage-A angle ledger | 14 | 0 |
| Stage-B primary | 55,800 | 0 |
| Stage-B fixed source | 111,600 | 0 |
| Allocation trial layout eligibility | 147,000 | 0 |

The pooled ledger satisfies

\[
B_{\mathrm{fwd}}+B_{\mathrm{rev}}=B_{\mathrm{budget}}.
\]

The asymmetric duplex controls additionally have explicitly reserved idle reverse capacity.

### Primary U12 examples

| Bits | Forward | Reverse | Example depth layout | Total |
|---:|---:|---:|---|---:|
| 256 | 242 | 14 | 9×10+2 | 256 |
| 512 | 498 | 14 | 18×11+6 | 512 |
| 1,024 | 1,010 | 14 | 40×9+4 | 1,024 |

The independently aggregated depth-quantization error is 5.8314, 1.4826 and 0.3700 mm RMS at eight, ten and twelve bits respectively.

The implementation is a logical bit-field simulation. It does not implement a physical transport or actual CRC computation. Its cost accounting is consistent with the declared protocol.

**P2 bit ledger: PASS.**

---

## 6.4 Resource audit

### R6-P1

I cross-checked `gpu_runtime.json` against all seven corresponding local execution receipts.

| Stage | Seconds |
|---|---:|
| Pilot | 2.791771 |
| Stage A | 121.203886 |
| Initial BC encode | 21.548828 |
| Failed decoder attempt | 0.284866 |
| Repeated BC encode | 21.469455 |
| Successful decode and matching | 105.430199 |
| Precision/indexing audit | 14.129787 |
| **Total** | **286.85879283677787** |

- Registered GPU limit — 720 seconds.
- Used — **4.781 GPU-minutes**.
- Maximum PyTorch reserved memory — **1,442 MiB**.
- `CUDA_VISIBLE_DEVICES='2'` set before scientific imports.
- All execution receipts agree with the recorded total.
- The failed attempt and repeated encoder execution are included.

The device configuration and receipts support GPU 2-only execution. Independent historical GPU process telemetry was unavailable.

The initial decoder failure was a CPU/CUDA tensor-device mismatch in latent grid construction. The current code constructs the grid on the latent device. The corrected execution and packet evidence are consistent.

### R6-P2

- CUDA visibility explicitly disabled.
- NumPy, SciPy, PIL, pandas and a CPU C numerical search routine used.
- No GPU model or CUDA execution path identified.
- Both retained execution logs show CPU registration and allocation processing.

**Resource disposition: PASS for both experiments.**

The present audit itself used CPU only.

---

# 7. Final scientific assessment

## R6-P1

The experiment establishes a reproducible physical phase preference in the frozen VAE. It also shows that conventional sampling and interpolation can generate substantial phase-dependent stereo errors.

The findings do not establish a sufficiently generalizable harmonic mechanism or a competitive equal-bit stereo communication method.

The strongest result remains the predictive codec's large advantage, including after excluding its field-only decoder. Monocular alignment confounding explains four quality failures, while twelve substantive quality failures remain.

```text
R6-P1
NUMERICAL_REPRODUCTION: PASS
RAW_DK_MAX_ABS_DIFF: 0.0
RAW_SCENE_MAX_ABS_DIFF: 4.547473508864641e-13
REPORT_MAX_ABS_DIFF: 0.00499794404375109
GATE_MAX_ABS_DIFF: 0.003821605384416671
CODE_AND_CONFOUNDER_AUDIT: CAVEATED
HOLDOUT_INTEGRITY: PASS (0/13 recorded)
BITS: PASS
RESOURCES: PASS
GATES: 2/8
CONFIRMATION_AUTHORIZATION: BLOCKED (KILL UPHELD)
```

## R6-P2

The experiment validates the controlled orientation law and consistent physical whitening.

Its receiver-information proxy fails to translate into sufficient practical registration gains. The exact-layout intervention, unrounded numerical replay, restored-tile diagnostic, map-weight sensitivity and individual episode inspection all reinforce this conclusion.

The failed Oracle should be interpreted narrowly. It establishes insufficient headroom for the implemented greedy covariance-based policy under this registration protocol. It does not establish a general impossibility theorem for receiver-private feedback.

```text
R6-P2
NUMERICAL_REPRODUCTION: PASS
TRAJECTORY_MAX_ABS_DIFF: 0.0
CPU_PRIMARY_REPLAY_MAX_ABS_DIFF: 0.0
REPORT_MAX_ABS_DIFF: 0.000499999999995282
GATE_MAX_ABS_DIFF: 4.618527782440651e-14
CODE_AND_CONFOUNDER_AUDIT: CAVEATED
HOLDOUT_INTEGRITY: PASS (0/13 recorded)
BITS: PASS
RESOURCES: PASS
GATES: 3/10
CONFIRMATION_AUTHORIZATION: BLOCKED (KILL UPHELD)
```

## Final recommendation

**Close Round 6 Phase 4 with both KILL decisions preserved.** Retain the raw observations, failed first-run evidence, corrected unit replay, and negative communication results. Neither experiment warrants confirmation expenditure or opening any locked holdout.

The identified caveats affect scientific interpretation and reproducibility documentation. None supplies evidence sufficient to require a verdict-changing retest.