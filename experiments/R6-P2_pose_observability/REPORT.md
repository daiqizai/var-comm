# R6-P2 · Blind-3 pose observability feedback

**KILL on TUM-RGBD-DEV5.** The 12-bit translation direction (U12) produced gains of **-5.773 / -9.182 / -8.866%** at 256, 512 and 1,024 bits against the best pooled no-feedback method. Across all six directional variants and three budgets, the highest observed gain was **-3.173%** (FB-TransDir-ut at 6 index bits and 1024 total bits). Searching across cells gives an optimistic diagnostic. No holdout inference is warranted.

## Gate decisions

| Gate | Threshold | Observed at 256 / 512 / 1,024 bits | Verdict |
|---|---|---|---|
| P2-G0 | Controlled projection R² ≥ 0.90 | 1.000 | PASS |
| P2-G1 | Oracle gain over SourceOpt ≥ 15% | -16.859 / -8.574 / 4.361 | FAIL |
| P2-G2 | ≥ 60% of positive oracle MSE reduction | undefined / undefined / -98.534 | FAIL |
| P2-G3 | ≥ 10% RMSE gain in at least two budgets | -5.773 / -9.182 / -8.866 | FAIL |
| P2-G4 | ≥ 70% removed and positive fixed-source gain | removed undefined / undefined / undefined%, fixed -7.677 / -4.677 / 1.830% | FAIL |
| P2-G5 | Within 2% with lower complexity or ≥ 3% better | gain vs matched book 5.802 / 8.271 / -5.094% | PASS |
| P2-G6 | At least four trajectory wins | 1 / 1 / 1 | FAIL |
| P2-G7 | Rotation ≤ +3% and failure ≤ +1 pp | 2.219 / 1.063 / 7.981% and 3.000 / 0.333 / 0.667 pp | FAIL |
| P2-G8 | 95% lower bound > 3% | -16.164 / -14.331 / -13.977 | FAIL |
| P2-G9 | Maximum unit shift < 1 pp | A 0, B 3.10862447e-13 pp | PASS |

The specification fixes two budgets for G3 and leaves the cross-budget rule for the other gates unspecified. We use the same two-of-three convention for the headline on G1–G8 and show every cell in [gate_verdict.json](results/gate_verdict.json). U12 was designated for the headline before inspecting Stage B metrics. V denotes the weakest direction and U the translation direction. Positive gain is 100 × (1 − method RMSE / reference RMSE). An undefined recovery or removal ratio fails its gate because it has no positive denominator. G2 uses squared RMSE and also records the RMSE fraction. G5 compares at the same rate. The table below also compares with the best policy rate.

| Bits | G1 | G2 | G3 | G4 | G5 | G6 | G7 | G8 |
|---|---|---|---|---|---|---|---|---|
| 256 | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | FAIL | FAIL |
| 512 | FAIL | FAIL | FAIL | FAIL | PASS | FAIL | PASS | FAIL |
| 1024 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL |

G5 passes for U12 at 256 and 512 bits only. If success is required at every budget, U12 fails G5 as well. U6 and U9 each meet the matched-rate G5 criterion at all three budgets. No direction and rate achieves even a single positive gain against the best pooled zero-feedback comparator.

| Bits | Best zero | U12 gain % | 95% paired interval % | Shuffled gain % | Fixed gain % | Vs best policy % |
|---|---|---|---|---|---|---|
| 256 | ZeroFB-SourceOpt | -5.773 | -16.164 / 3.813 | -11.271 | -7.677 | 5.802 |
| 512 | ZeroFB-SourceOpt | -9.182 | -14.331 / -4.802 | -12.417 | -4.677 | 1.379 |
| 1024 | ZeroFB-SharedHist | -8.866 | -13.977 / -1.163 | -4.071 | 1.830 | -6.873 |

**Immediate kill checks**

- The free-covariance oracle's gains over SourceOpt were -16.859 / -8.574 / 4.361%. This greedy linearized oracle bounds access to private information. It cannot bound nonlinear ICP performance, and negative gains do not prove that all uses of receiver state are futile.
- Exact acknowledgement replay recovered the same whitened matrix, ordered indices and realized errors as the oracle. The largest gain of any charged direction against that disclosure baseline was 9.710%. The median relative Frobenius error of the unacknowledged expected covariance was 6.14%. Only the disclosure audit grants the complete reception log.
- The **six-bit policy book** did not consistently dominate. It beat every directional rate at 1,024 total bits, but U12 gains against it across the three budgets were 7.392 / 3.371 / -6.873%. Lower error against a policy book alone cannot establish the primary claim. The comparator optimizes a finite training proxy and has no global optimality guarantee.

## Communication ledger

A 160 × 120 raster has 19,200 positions and requires **15** bits. Every current update has a six-bit point-count header. Each point uses a raster index, one transmitted validity flag and an integer depth on [0.3, 5.5] m. Retained points always set the flag. The two reverse framing bits are charged for every positive index rate. Mode, rates, fold codebooks and circuit capacities are fixed before transmission. There is no per-update signaling of fitted parameters, source normals, target matches, private indices outside the code or extra poses. This is a bit-field simulation, without physical channel coding or an implemented CRC.

| Total | Index b | Forward | Reverse | Depth payload formula | Possible n |
|---|---|---|---|---|---|
| 256 | 0 | 256 | 0 | 250 − 16n | 9–10 |
| 256 | 6 | 248 | 8 | 242 − 16n | 9–10 |
| 256 | 9 | 245 | 11 | 239 − 16n | 9–9 |
| 256 | 12 | 242 | 14 | 236 − 16n | 9–9 |
| 512 | 0 | 512 | 0 | 506 − 16n | 18–21 |
| 512 | 6 | 504 | 8 | 498 − 16n | 18–20 |
| 512 | 9 | 501 | 11 | 495 − 16n | 18–20 |
| 512 | 12 | 498 | 14 | 492 − 16n | 17–20 |
| 1024 | 0 | 1024 | 0 | 1018 − 16n | 36–42 |
| 1024 | 6 | 1016 | 8 | 1010 − 16n | 35–42 |
| 1024 | 9 | 1013 | 11 | 1007 − 16n | 35–41 |
| 1024 | 12 | 1010 | 14 | 1004 − 16n | 35–41 |

For Stage B the forward allocation is exhausted exactly. Divide depth payload by n, use the integer quotient for every point, and refine the first remainder points by one bit each. Enumerate **every** n whose mean depth is at least 8 and below 13 bits. Some points can therefore reach 13 bits. Zero feedback has a larger forward envelope at every pooled budget. The layout and sampling design minimize training mean squared translation error independently at each capacity. Charged arms use the training-optimal SourceOpt point count for their reduced forward capacity. This controls the packet format across feedback types. It does not guarantee optimal allocation for each feedback method individually.

Each entry below is points × base depth bits + number of refined points. The exact per-update design, point count and bit split are in the episode CSV.

| Bits | Zero FB | desk | desk2 | room | xyz | office |
|---|---|---|---|---|---|---|
| 256 | ZeroFB-SharedHist | 10×9+0 | 10×9+0 | 10×9+0 | 10×9+0 | 10×9+0 |
| 256 | ZeroFB-SourceOpt | 10×9+0 | 9×11+7 | 9×11+7 | 10×9+0 | 10×9+0 |
| 256 | ZeroFB-Uniform | 9×11+7 | 9×11+7 | 9×11+7 | 9×11+7 | 9×11+7 |
| 512 | ZeroFB-SharedHist | 21×8+2 | 21×8+2 | 19×10+12 | 21×8+2 | 21×8+2 |
| 512 | ZeroFB-SourceOpt | 18×12+2 | 18×12+2 | 18×12+2 | 18×12+2 | 18×12+2 |
| 512 | ZeroFB-Uniform | 21×8+2 | 21×8+2 | 19×10+12 | 20×9+6 | 21×8+2 |
| 1024 | ZeroFB-SharedHist | 41×8+34 | 41×8+34 | 41×8+34 | 41×8+34 | 41×8+34 |
| 1024 | ZeroFB-SourceOpt | 41×8+34 | 42×8+10 | 38×10+30 | 38×10+30 | 38×10+30 |
| 1024 | ZeroFB-Uniform | 39×10+4 | 42×8+10 | 42×8+10 | 42×8+10 | 42×8+10 |

Direct depth check on valid in-range grid samples in all 300 frames, before normal filtering.

| Depth bits | Step mm | RMSE mm | Max mm |
|---|---|---|---|
| 8 | 20.392 | 5.831 | 10.192 |
| 10 | 5.083 | 1.483 | 2.540 |
| 12 | 1.270 | 0.370 | 0.635 |

In Stage A a nominal 32-bit measurement includes 15 position bits, one flag and 16 depth bits. Both directions pay the same header costs as Stage B. The three budgets carry 7, 15 and 31 points. All remaining forward bits refine depth using the same quotient rule. Consequently the reverse cost in A reduces precision only. The measurement noise model adds independent uniform-quantizer variance (step² / 12) to the Gaussian residual variance. No realized surface normals are sent in either stage.

## Physical model and feedback

Pose coordinates are rotation then translation, with prior standard deviations 0.05 rad and 0.05 m, giving characteristic length 1 m. A whitened row is [0.05 (p × n), σt n] / σres and H = I + Σ jᵀj. The centimeter replay multiplies coordinates, map depths, translations, length thresholds, σt and σres by 100. Dimensionless selection inputs are rounded to eight decimals to stabilize discrete choices. The ICP residuals and transforms use native floating-point coordinates in each pass.

With S = H⁻¹, a row reduces translation trace by ‖(Sjᵀ)ₜ‖² / (1 + jSjᵀ). Greedy selectors update the covariance after each choice by the rank-one inverse formula. V is the weakest axis of H. U is the principal axis of S Pₜᵀ Pₜ S. U maximizes the numerator for a unit vector. The denominator generally changes too, so U need not maximize the full ratio. Both use seven Lloyd iterations with antipodal alignment, nearest absolute dot product and train-fitted mean variances along and transverse to the decoded axis. The scalar comparator uses empirical quantiles of translation trace to decode an isotropic covariance. Shuffles derange labels within sorted trace blocks, separately for V and U. B uses blocks of six within held trajectory and map variant. A uses about 32 per block.

**Policy VQ.** Each of 64, 512 or 4,096 entries specifies a full prior for greedy translation-risk selection over sender normals and the depth- and position-dependent moment p × n. These joint attributes encode leverage and coupling. A policy can adapt after each selected sample. Starting from sampled training states, evaluate each policy's entire design on two fixed training source pools. Assign training states by minimizing the mean exact posterior translation trace over those two designs. For each occupied cell propose the inverse mean covariance as its new prior, retaining that change only if it reduces summed cell loss. One generalized Lloyd update uses up to 4,096 training states per rate and point count. The receiver exhaustively scores all codewords on the two reference designs using its own H, never the current source. The C routine accelerates these 6 × 6 Cholesky scores only and is checked against NumPy on random SPD matrices before running. The two-pool approximation, discrete updates, possible redundant entries and mismatch between Bayes risk and correspondence errors limit the baseline.

**Complexity for G5.** Per entry a direction stores six numbers and uses one six-coordinate dot product after the common eigensystem work. Its two variance parameters are global. A policy prior needs 21 independent entries and the receiver stores two additional symmetric design matrices (42 numbers) per point count, solving two SPD problems per candidate. At 12 bits that is 24,576 direction coordinates versus 258,048 independent policy/design entries per count. The transmitted indices have equal length. These counts quantify storage and operations. Latency was not measured.

## Stage A · exact posterior translation RMS in cm

10,000 independent training draws and 10,000 evaluation draws, with 2,000 per regime. Synthetic patch centers lie on camera rays with random local surface orientations. Two dominant perpendicular planes or one plane induce one or multiple weak modes. Other regimes vary depth scale (0.5–5 m with local scatter), displace the centroid, or vary the probability of sharing receiver normals from 0 to 0.9. Each map uses 48 rows, each candidate pool 200. Source estimates include 6 mm position noise and Gaussian normal perturbations of scale 0.07 before normalization. Measurement standard deviation varies from 12 to 35 mm. Risks use the true selected rows. The free oracle also gets true candidate rows. These are square roots of mean posterior trace, distinct from realized ICP errors.

| Method | Index bits | 256 | 512 | 1,024 |
|---|---|---|---|---|
| FB-Eigenvector-vmin | 6 | 3.837 | 3.251 | 2.751 |
| FB-Eigenvector-vmin | 9 | 3.832 | 3.250 | 2.750 |
| FB-Eigenvector-vmin | 12 | 3.831 | 3.249 | 2.750 |
| FB-PolicyCodebook | 6 | 3.752 | 3.206 | 2.738 |
| FB-PolicyCodebook | 9 | 3.724 | 3.177 | 2.717 |
| FB-PolicyCodebook | 12 | 3.720 | 3.172 | 2.706 |
| FB-ScalarUncert | 6 | 3.878 | 3.241 | 2.720 |
| FB-ScalarUncert | 9 | 3.878 | 3.241 | 2.720 |
| FB-ScalarUncert | 12 | 3.878 | 3.241 | 2.720 |
| FB-Shuffled | 6 | 3.897 | 3.275 | 2.755 |
| FB-Shuffled | 9 | 3.895 | 3.275 | 2.755 |
| FB-Shuffled | 12 | 3.895 | 3.275 | 2.755 |
| FB-Shuffled-vmin | 6 | 3.896 | 3.277 | 2.756 |
| FB-Shuffled-vmin | 9 | 3.894 | 3.276 | 2.756 |
| FB-Shuffled-vmin | 12 | 3.897 | 3.277 | 2.756 |
| FB-TransDir-ut | 6 | 3.853 | 3.257 | 2.752 |
| FB-TransDir-ut | 9 | 3.849 | 3.255 | 2.752 |
| FB-TransDir-ut | 12 | 3.849 | 3.255 | 2.751 |
| Oracle-FullRx | 0 | 3.619 | 3.114 | 2.674 |
| ZeroFB-SourceOpt | 0 | 4.147 | 3.496 | 2.935 |
| ZeroFB-Uniform | 0 | 4.733 | 4.169 | 3.578 |

| Stage A regime, 256 bits | SourceOpt | Oracle | V12 | U12 | Policy12 |
|---|---|---|---|---|---|
| correlation | 3.498 | 2.991 | 3.194 | 3.194 | 3.059 |
| coupling | 5.535 | 5.154 | 5.343 | 5.338 | 5.284 |
| multiple | 4.134 | 3.386 | 3.621 | 3.722 | 3.530 |
| scale | 3.503 | 2.985 | 3.210 | 3.211 | 3.074 |
| single | 3.711 | 3.096 | 3.348 | 3.350 | 3.164 |

### Controlled single-axis intervention

At 256 bits with a six-bit index and two framing bits, rotate a rank-one design of seven identical 2 cm-noise rows relative to the weak translation axis of two walls. Project the added information on the actual weakest eigenvector. At each angle, 10,000 paired Gaussian prior and measurement-noise draws give the sampled error. This deliberately constructed case has projected gain 43.75 cos² θ by design. Its R² is a sanity check with no implication that a real map has one weak dimension.

| Angle | cos² | Projected information | Sample RMSE (cm) | Posterior RMS (cm) |
|---|---|---|---|---|
| 0.000 | 1.000 | 43.750 | 1.767 | 1.770 |
| 15.000 | 0.933 | 40.819 | 1.795 | 1.798 |
| 30.000 | 0.750 | 32.813 | 1.891 | 1.896 |
| 45.000 | 0.500 | 21.875 | 2.106 | 2.113 |
| 60.000 | 0.250 | 10.938 | 2.582 | 2.593 |
| 75.000 | 0.067 | 2.931 | 3.701 | 3.728 |
| 90.000 | 0.000 | 0.000 | 5.136 | 5.193 |

## Stage B · TUM-RGBD-DEV5

All 300 depth SHA-256 values and nearest official groundtruth.txt poses matched the supplied manifest. Depth uses the listed fr1/fr2/fr3 intrinsics, factor 5,000, and every fourth pixel at offset two. The ground-truth pose is used to score errors, initialize a controlled pose perturbation and align **earlier** views. This assumes accurate historical poses. The current receiver never sees the true current pose, current map correspondences, unsent depth or sender normals. TUM RGB-D data are credited to the Technical University of Munich benchmark authors under CC BY 4.0 as recorded in the DEV5 manifest.

Each of five trajectories contributes three 20-frame bursts. Frames 10–19 (zero-based) have two perturbations each, giving 300 primary episodes from 150 distinct source frames. Translation magnitude is uniform over 3–6 cm and rotation over 2–4°, with random axes. Four of eight previous views are retained and each 20 × 20 tile is independently erased with probability 0.4 (observed 40.17%). Earlier dense depth packets and aligned past poses are pre-existing history outside the current update. History replay uses the same tile-local normals. The full disclosure result assumes acknowledgements are already shared, with no free acknowledgement in the private-map experiment.

The map matrix sums normals and moments in the initial pose frame at 4 cm residual scale, weighted by 1/1,000 per sample to limit correlated pixel evidence. This is an observability proxy, separate from the ICP solver. SourceOpt chooses on four training groups among greedy D-optimal design, identity-prior translation selection and expected history replay (0.3 marginal delivery per view/tile across all eight prior attempts). Uniform draws without replacement from eligible pixels. All samplers share a pool of 200 pixels. The no-acknowledgement source designs are independent of which four views arrived. LOTO fitting uses 240 training episodes per fold, with 24 masks per episode including the original, giving 5,760 training matrices for the largest book. Augmentation adds no independent trajectories. The unseen group's data enter neither layout selection nor codebook fitting.

The receiver decodes the transmitted points and runs five damped point-to-plane Gauss–Newton updates in the initial camera frame using SciPy cKDTree nearest neighbors, an 18 cm distance limit, a 2.5 cm Huber transition and identity damping in prior coordinates. Only map normals are available, so no source-normal angle test is used. Fewer than six matches freezes the estimate and counts as failure. Other failures have translation error above 10 cm. Every estimate remains in RMSE, including frozen cases. The initial translation RMSE was **4.590 cm**. Rotation is the geodesic angle to ground truth.

### Pooled translation RMSE in cm

| Method | Index bits | 256 | 512 | 1,024 |
|---|---|---|---|---|
| FB-Eigenvector-vmin | 6 | 4.314 | 3.898 | 3.536 |
| FB-Eigenvector-vmin | 9 | 4.450 | 4.067 | 3.633 |
| FB-Eigenvector-vmin | 12 | 4.256 | 4.031 | 3.614 |
| FB-PolicyCodebook | 6 | 4.607 | 4.217 | 3.456 |
| FB-PolicyCodebook | 9 | 4.813 | 4.131 | 3.539 |
| FB-PolicyCodebook | 12 | 4.529 | 4.442 | 3.515 |
| FB-ScalarUncert | 6 | 4.026 | 3.972 | 3.482 |
| FB-ScalarUncert | 9 | 4.071 | 4.001 | 3.499 |
| FB-ScalarUncert | 12 | 4.040 | 3.996 | 3.478 |
| FB-Shuffled | 6 | 4.045 | 3.846 | 3.718 |
| FB-Shuffled | 9 | 4.372 | 3.990 | 3.489 |
| FB-Shuffled | 12 | 4.488 | 4.195 | 3.531 |
| FB-Shuffled-vmin | 6 | 4.229 | 3.955 | 3.625 |
| FB-Shuffled-vmin | 9 | 4.419 | 4.121 | 3.602 |
| FB-Shuffled-vmin | 12 | 4.272 | 4.196 | 3.630 |
| FB-TransDir-ut | 6 | 4.330 | 3.902 | 3.501 |
| FB-TransDir-ut | 9 | 4.345 | 4.017 | 3.541 |
| FB-TransDir-ut | 12 | 4.267 | 4.074 | 3.694 |
| Oracle-FullRx | 0 | 4.714 | 4.052 | 3.393 |
| ZeroFB-SharedHist | 0 | 4.714 | 4.052 | 3.393 |
| ZeroFB-SourceOpt | 0 | 4.034 | 3.732 | 3.548 |
| ZeroFB-Uniform | 0 | 4.422 | 4.453 | 3.554 |

### Held-out translation RMSE in cm

The gain column uses the pooled best zero-feedback family for the corresponding budget, kept fixed across trajectories. The last three columns before gain use 12 index bits.

| Bits | Held-out | Uniform | SourceOpt | Shared = oracle | V12 | U12 | Policy12 | U12 gain % |
|---|---|---|---|---|---|---|---|---|
| 256 | 1_desk | 4.330 | 4.256 | 5.635 | 5.176 | 4.672 | 4.933 | -9.771 |
| 256 | 1_desk2 | 4.593 | 4.072 | 4.602 | 3.811 | 4.659 | 4.867 | -14.425 |
| 256 | 1_room | 5.251 | 5.081 | 4.985 | 4.705 | 4.638 | 4.725 | 8.709 |
| 256 | 2_xyz | 3.470 | 2.815 | 3.682 | 3.761 | 3.526 | 3.423 | -25.280 |
| 256 | 3_long_office_household | 4.276 | 3.596 | 4.445 | 3.602 | 3.680 | 4.529 | -2.340 |
| 512 | 1_desk | 4.240 | 4.164 | 4.912 | 4.158 | 4.429 | 5.251 | -6.381 |
| 512 | 1_desk2 | 4.733 | 4.644 | 4.813 | 4.620 | 4.934 | 5.307 | -6.250 |
| 512 | 1_room | 5.013 | 4.073 | 4.202 | 4.806 | 4.697 | 4.687 | -15.328 |
| 512 | 2_xyz | 3.299 | 2.540 | 2.609 | 2.755 | 2.485 | 2.812 | 2.139 |
| 512 | 3_long_office_household | 4.771 | 2.774 | 3.214 | 3.453 | 3.287 | 3.610 | -18.499 |
| 1024 | 1_desk | 3.536 | 3.663 | 3.648 | 3.669 | 3.673 | 3.570 | -0.692 |
| 1024 | 1_desk2 | 4.664 | 4.857 | 4.555 | 5.283 | 5.185 | 5.127 | -13.842 |
| 1024 | 1_room | 3.229 | 3.458 | 3.204 | 3.334 | 3.730 | 3.316 | -16.409 |
| 1024 | 2_xyz | 2.344 | 2.254 | 2.211 | 2.055 | 2.166 | 2.133 | 2.063 |
| 1024 | 3_long_office_household | 3.603 | 2.981 | 2.890 | 2.928 | 3.040 | 2.682 | -5.188 |

### Other pose metrics

| Bits | Method | Median cm | P90 cm | Rotation ° | Fail % | Frozen % | Final matches |
|---|---|---|---|---|---|---|---|
| 256 | FB-Eigenvector-vmin-12 | 2.870 | 7.019 | 3.032 | 6.000 | 4.000 | 8.537 |
| 256 | FB-PolicyCodebook-12 | 2.986 | 7.170 | 3.334 | 11.667 | 7.667 | 8.267 |
| 256 | FB-TransDir-ut-12 | 2.905 | 6.730 | 2.972 | 7.333 | 4.333 | 8.520 |
| 256 | Oracle-FullRx | 3.141 | 7.155 | 3.115 | 9.667 | 6.000 | 9.160 |
| 256 | ZeroFB-SharedHist | 3.141 | 7.155 | 3.115 | 9.667 | 6.000 | 9.160 |
| 256 | ZeroFB-SourceOpt | 2.501 | 6.847 | 2.908 | 4.333 | 2.333 | 9.157 |
| 256 | ZeroFB-Uniform | 3.165 | 6.726 | 2.617 | 4.667 | 2.333 | 8.750 |
| 512 | FB-Eigenvector-vmin-12 | 2.358 | 6.844 | 2.816 | 2.000 | 0.333 | 16.913 |
| 512 | FB-PolicyCodebook-12 | 2.177 | 7.051 | 2.627 | 6.333 | 2.000 | 16.710 |
| 512 | FB-TransDir-ut-12 | 2.193 | 6.802 | 2.646 | 3.000 | 0.333 | 16.953 |
| 512 | Oracle-FullRx | 2.172 | 6.926 | 2.668 | 4.333 | 1.667 | 19.267 |
| 512 | ZeroFB-SharedHist | 2.172 | 6.926 | 2.668 | 4.333 | 1.667 | 19.267 |
| 512 | ZeroFB-SourceOpt | 2.017 | 5.960 | 2.618 | 2.667 | 0.333 | 17.097 |
| 512 | ZeroFB-Uniform | 2.741 | 7.526 | 2.331 | 2.667 | 0.000 | 19.850 |
| 1024 | FB-Eigenvector-vmin-12 | 1.704 | 6.153 | 2.323 | 1.667 | 0.000 | 38.283 |
| 1024 | FB-PolicyCodebook-12 | 1.587 | 5.438 | 2.360 | 2.000 | 0.000 | 38.100 |
| 1024 | FB-TransDir-ut-12 | 1.649 | 6.167 | 2.393 | 2.667 | 0.000 | 38.290 |
| 1024 | Oracle-FullRx | 1.567 | 5.494 | 2.216 | 2.000 | 0.000 | 38.977 |
| 1024 | ZeroFB-SharedHist | 1.567 | 5.494 | 2.216 | 2.000 | 0.000 | 38.977 |
| 1024 | ZeroFB-SourceOpt | 1.619 | 5.652 | 2.272 | 2.333 | 0.000 | 37.433 |
| 1024 | ZeroFB-Uniform | 1.993 | 5.593 | 1.902 | 1.333 | 0.000 | 40.297 |

### Where ICP lost accuracy

At 256 bits U12 increased the frozen fraction by 2 percentage points over SourceOpt. At 512 bits the two froze equally often, but the U12 90th percentile was 6.80 cm versus 5.96 cm. At 1,024 bits neither U12 nor SharedHist froze, yet U12 was worse by 8.87% in translation and 7.98% in rotation. Losses therefore extend beyond six-match failures. The 1,024-bit gap was especially large in desk2 and room. At all three budgets U12 won on only one held-out trajectory.

In A, a high-information row is guaranteed to contribute the specified Gaussian observation. In B, a row selected for its normal or leverage may match a different surface or land on an erased tile. The global map proxy does not encode the spatial probability of a successful match. We did not isolate the causal contribution of correspondence errors. The scalar control even had lower RMSE than U12 at every budget. The dedicated reverse-slot test below also finds no positive directional gain, so spending reverse bits alone does not explain the result.

### Fixed-source intervention

Replay perturbation zero against four maps for each source, holding the 200 candidates, initial pose and attempted history fixed. Variant zero overlaps the primary evaluation. The 600 registrations share 150 current source frames. Pairwise angles use unsigned axes. Distinct indices and angles show whether the manipulation changed receiver state.

| Trajectory | Median V angle ° | Median U angle ° | Mean distinct U12 codes of four |
|---|---|---|---|
| 1_desk | 3.826 | 4.951 | 3.233 |
| 1_desk2 | 4.671 | 4.913 | 2.967 |
| 1_room | 8.217 | 7.250 | 3.467 |
| 2_xyz | 3.549 | 2.465 | 2.400 |
| 3_long_office_household | 7.395 | 9.999 | 3.333 |

| Method | Index bits | 256 | 512 | 1,024 |
|---|---|---|---|---|
| FB-Eigenvector-vmin | 6 | 4.241 | 3.972 | 3.422 |
| FB-Eigenvector-vmin | 9 | 4.442 | 4.020 | 3.429 |
| FB-Eigenvector-vmin | 12 | 4.386 | 4.091 | 3.283 |
| FB-PolicyCodebook | 6 | 4.356 | 4.207 | 3.571 |
| FB-PolicyCodebook | 9 | 4.630 | 4.035 | 3.424 |
| FB-PolicyCodebook | 12 | 4.488 | 4.154 | 3.416 |
| FB-Shuffled | 6 | 4.147 | 3.917 | 3.536 |
| FB-Shuffled | 9 | 4.250 | 3.925 | 3.486 |
| FB-Shuffled | 12 | 4.308 | 4.005 | 3.447 |
| FB-Shuffled-vmin | 6 | 4.215 | 4.011 | 3.462 |
| FB-Shuffled-vmin | 9 | 4.348 | 4.211 | 3.440 |
| FB-Shuffled-vmin | 12 | 4.363 | 4.206 | 3.340 |
| FB-TransDir-ut | 6 | 4.282 | 3.761 | 3.408 |
| FB-TransDir-ut | 9 | 4.375 | 3.865 | 3.337 |
| FB-TransDir-ut | 12 | 4.295 | 3.948 | 3.266 |
| ZeroFB-SharedHist | 0 | 4.724 | 4.147 | 3.327 |
| ZeroFB-SourceOpt | 0 | 4.036 | 3.772 | 3.421 |
| ZeroFB-Uniform | 0 | 3.989 | 4.079 | 3.513 |

### Fixed asymmetric duplex

Reserve a dedicated reverse slot of b + 2 bits. The no-feedback arm leaves that capacity idle and reoptimizes at the same forward capacity as the feedback arm. Report the best of the three zero-feedback designs. This is a capacity-partition simulation with no reverse-to-forward conversion.

| Total | Forward | Reserved reverse | Best zero cm | V gain % | U gain % |
|---|---|---|---|---|---|
| 256 | 248 | 8 | 3.911 | -10.317 | -10.705 |
| 256 | 245 | 11 | 3.975 | -11.928 | -9.297 |
| 256 | 242 | 14 | 4.011 | -6.113 | -6.376 |
| 512 | 504 | 8 | 3.757 | -3.738 | -3.846 |
| 512 | 501 | 11 | 3.729 | -9.067 | -7.735 |
| 512 | 498 | 14 | 3.848 | -4.769 | -5.894 |
| 1024 | 1016 | 8 | 3.470 | -1.878 | -0.875 |
| 1024 | 1013 | 11 | 3.525 | -3.058 | -0.434 |
| 1024 | 1010 | 14 | 3.378 | -6.972 | -9.348 |

### Physical unit replay

The table compares U12 against SourceOpt in A and the strongest zero-feedback family in B. G9 uses the maximum absolute shift across both directions, all rates and budgets, including the intervention.

| Stage | Budget | U12 gain m % | U12 gain cm % | Absolute Δ pp |
|---|---|---|---|---|
| A | 256 | 7.196 | 7.196 | 0 |
| A | 512 | 6.887 | 6.887 | 0 |
| A | 1024 | 6.240 | 6.240 | 0 |
| B | 256 | -5.773 | -5.773 | 1.7763568e-13 |
| B | 512 | -9.182 | -9.182 | 8.8817842e-14 |
| B | 1024 | -8.866 | -8.866 | 8.8817842e-14 |
| Fixed | 256 | -7.677 | -7.677 | 2.220446e-14 |
| Fixed | 512 | -4.677 | -4.677 | 2.220446e-14 |
| Fixed | 1024 | 1.830 | 1.830 | 5.5511151e-14 |

**Diagnostic history.** The initial B replay failed G9 by reaching a 5.951823 pp shift. Floating comparisons at the 45 mm discontinuity threshold changed 3,091 candidate memberships in 99 frames. The corrected implementation compares native integer depth ticks against 225 and uses integer input ticks for depth rounding. Both unit systems were rerun, including selection, all folds, ICP and allocation trials. The rerun also admits the expected-history design and applies slot-specific quantization variance in the Stage A oracle. First-run data and code are retained locally in .cache/first_run. The original A row-count assertion omitted the second shuffled control. A precision edit temporarily scaled the prior in the independent angle sweep. Replaying the sweep with the identity prior reproduced the original sweep byte for byte. The corrected verification checks 21 method/rate combinations at three budgets in both units, totaling 1,260,000 rows.

## Statistical interpretation and reproduction

The paired 10,000-draw percentile bootstrap resamples five whole trajectories with replacement, recomputing the strongest no-feedback family per draw. It conditions on out-of-fold predictions and does not retrain models. Five clusters mean coarse intervals, correlated folds and limited power. Frame reuse and repeated masks do not increase the independent group count. The policy and direction studies are development comparisons with no multiple-testing adjustment. All rates, both shuffles and every individual gate result remain available in the CSVs and JSONs.

Use the supplied frozen_visual_py310 interpreter from this directory. Run the following in order.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/.cache" XDG_CACHE_HOME="$PWD/.cache" PYTHONDONTWRITEBYTECODE=1
mkdir -p .cache
PY=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$PY" -B run_stage_a.py
"$PY" -B run_stage_b.py
"$PY" -B report.py
"$PY" -B verify.py
```

The guard installs sys.addaudithook before scientific imports and records **0 violations** for monitored Python events. Its scope is Python audit events. The CSV reconstruction checks all numeric fields for finite values, recalculates tables and verdicts, and checks forward plus reverse plus explicitly idle capacity. See [results](results/) for all outputs, including layout trials and checksums. No locked holdouts were used.
