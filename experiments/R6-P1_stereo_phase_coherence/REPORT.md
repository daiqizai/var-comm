# R6-P1 · Blind-2 stereo phase coherence

**KILL on DEV.** A phase preference survives real-image context, yet the training harmonic fails to predict held-out RAFT errors and the low-pass control exceeds the cap. Equal-bit coding does not establish a matched-quality communication advantage.

Gate evidence lists ZNCC first and RAFT second. Rates are 256, 512 and 1,024 total bits per pair. G8 is evaluated at each rate alongside G7.

| Gate | Verdict | Criterion and observed evidence |
| --- | --- | --- |
| P1-G1 | FAIL | Held-out harmonic R² ≥ 0.30 each. 0.644774, -0.289804 |
| P1-G2 | PASS | Modulation ≥ 15% each. 140.47%, 28.72% |
| P1-G3 | PASS | At least 24/32 within one. 32/32, 32/32 |
| P1-G4 | FAIL | Held-out R² ≥ 0.40 each. Best single predictor 0.731206, -0.134659 |
| P1-G5 | FAIL | Identity and low-pass ≤ 25% each, padding and phase checks. Low-pass 48.75%, 149.72% |
| P1-G6 | FAIL | All rates and deployable comparisons within 5% MSE and 0.01 LPIPS. 16 unmatched |
| P1-G7 | FAIL | ≥ 10% at two rates. -182.70%, -199.18%, -143.05% |
| P1-G8 | FAIL | Lower bound > 3% and ≥ 6/8 at two rates. -425.40% and 1/8, -488.13% and 0/8, -363.80% and 0/8 |

## A · Frozen representation and controls

All 128 DEV images cover 32 disparities × 8 phases for each of four codecs. Both matchers ran on every cell. Identical identity pairs reuse the same result across k. The first 32 images also cover absolute phase 3 and a tight-crop control. Images 0–63 fit the model. Images 64–127 alone score generalization. The two 32-image sensitivity runs are descriptive in-sample checks.

RGB lies in [0,1]. Input to KL-f8 is 2x−1. We use unscaled posterior means, fp16 frozen weights, and clipped decoder outputs. The common 128² region starts on an eight-pixel grid with real-image context. Crop origins move by −a and d−k−a. Slicing at 32+a and 32+a+k restores physical coordinates. A four-column right halo gives valid 9×9 windows even at x=36 and δ=35. The score uses x=36…123, y=16…111. ZNCC refines interior peaks by a parabola. RAFT-small uses 12 updates with mixed precision and negative horizontal flow. No flow clipping or outlier rejection is applied.

The 128² tight check has no input margin. It scores x=39…116 so all ZNCC candidates are valid. For RAFT the last k right columns come from a second tight reconstruction at q+8. Thus its field of view differs slightly. Decimation samples every eighth pixel before bicubic interpolation. The low-pass arm first applies a 25² Gaussian with σ=4. The image margins isolate the scored region from the filter edge.

Each cell is an image mean. Balanced least squares fits row and column means minus the grand mean, then projects the interaction onto cosine and sine. The strict test subtracts training main effects from test cells and uses 1−MSE/variance of that residual. The centered sensitivity subtracts test main effects without refitting the harmonic. Modulation uses the training mean. Tracking compares the empirical test minimum to d mod 8, with circular tolerance one. Identity has zero interaction, so its phase optimum and interaction R² are undefined.

| Arm | Matcher | Mean MSE | c | s | Amplitude | Modulation | R² | Centered R² | Hits /32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VAE0 | zncc | 25.314 | -15.5896 | 0.455255 | 15.5962 | 140.47% | 0.644774 | 0.713782 | 32 |
| VAE0 | raft | 0.0807391 | -0.00543378 | -0.0150378 | 0.0159894 | 28.72% | -0.289804 | 0.0538186 | 32 |
| VAE3 | zncc | 23.0342 | -15.7522 | 0.541868 | 15.7615 | 136.85% | 0.747304 | 0.747304 | 32 |
| VAE3 | raft | 0.108732 | -0.048597 | -0.0289857 | 0.0565848 | 104.08% | 0.096577 | 0.096577 | 32 |
| tight0 | zncc | 24.4762 | -16.0799 | 0.920099 | 16.1062 | 131.61% | 0.750868 | 0.750868 | 32 |
| tight0 | raft | 0.0830027 | -0.0330285 | -0.0134405 | 0.0356585 | 85.92% | 0.223646 | 0.223646 | 32 |
| identity0 | zncc | 0.252934 | 5.97038e-33 | 1.15556e-33 | 6.08118e-33 | 0.00% | — | — | — |
| identity0 | raft | 0.0280491 | 6.86113e-34 | 1.20371e-35 | 6.86218e-34 | 0.00% | — | — | — |
| decimate0 | zncc | 91.549 | -49.7066 | 0.425316 | 49.7084 | 118.74% | 0.641524 | 0.676236 | 32 |
| decimate0 | raft | 7031.61 | -4614.05 | -387.132 | 4630.26 | 190.84% | 0.502372 | 0.793187 | 32 |
| aa0 | zncc | 8.25395 | -7.5965 | 0.331857 | 7.60374 | 209.35% | 0.764982 | 0.796853 | 32 |
| aa0 | raft | 0.0774714 | -0.0215057 | -0.0105152 | 0.0239388 | 71.99% | -0.108921 | 0.0160546 | 32 |

Luma uses weights 0.299, 0.587 and 0.114. The central clean horizontal derivative weights aligned residual products. The 9² linearized local error divides the summed gradient–residual difference by summed gradient energy plus 10⁻⁴. Regression uses separately double-centered predictor cells and training-only slopes. Single-predictor R² determines G4. A joint fit tests sensitivity to collinearity.

| Matcher | Linear R² | Covariance R² | Joint R² | Linear centered | Covariance centered |
| --- | --- | --- | --- | --- | --- |
| zncc | 0.731206 | 0.551865 | 0.662464 | 0.802152 | 0.618789 |
| raft | -0.154686 | -0.134659 | -2.71899 | 0.505692 | 0.572667 |

| k | Left MSE | Left LPIPS | Right MSE | Right LPIPS |
| --- | --- | --- | --- | --- |
| 0 | 0.00442463 | 0.0610708 | 0.00439748 | 0.0616072 |
| 1 | 0.00442463 | 0.0610708 | 0.00439697 | 0.0618991 |
| 2 | 0.00442463 | 0.0610708 | 0.00439602 | 0.0614945 |
| 3 | 0.00442463 | 0.0610708 | 0.00439472 | 0.0619131 |
| 4 | 0.00442463 | 0.0610708 | 0.00439365 | 0.0616454 |
| 5 | 0.00442463 | 0.0610708 | 0.00439282 | 0.0618204 |
| 6 | 0.00442463 | 0.0610708 | 0.0043935 | 0.0617403 |
| 7 | 0.00442463 | 0.0610708 | 0.00439367 | 0.0618587 |

Both matchers favor alignment. Only ZNCC clears the out-of-sample harmonic threshold. The phase preference survives real context and the second absolute phase. Anti-aliasing leaves too much interaction to claim the proposed specificity. Aliased RAFT errors can be extremely large, so their raw scale is retained. The centered RAFT covariance sensitivity cannot rescue the strict training-main-effect test.

## B and C · Transmission protocol

| Key | Scheme |
| --- | --- |
| U | Indep-Unaligned-PVQ |
| P | Indep-PhaseAware-Deployable |
| S | Indep-PhaseAware-Shuffled |
| O | Indep-PhaseAware-Oracle |
| J | Joint-Stereo-PVQ |
| D | DispComp-Pred-PVQ |

O is a ground-truth diagnostic only. No oracle enters selection of a deployable winner. P uses the rounded median of source-only ZNCC modulo eight. S permutes those indices across the split with seed 61. O uses ground truth for translations and the rounded median valid disparity for a real crop. Encoder input has 192² real context. Each packet represents two central 4×16×16 posterior means. A phase crop starts k pixels earlier. The decoder undoes k in image space and reflects the last k missing columns using received pixels. No other samples are supplied to the receiver.

B uses eight translations per DEV image, d=(7i+j) mod 32 for j=0…7. Each image spans all residues and each d occurs 32 times. FIT has 16 spatially distributed pairs per image. The first 96 FIT images train mean-centered PCA and product quantizers. The final 32 select predictive splits using total two-view latent squared error. FIT contributes no evaluation rows. Independent views share a basis. Joint PCA sees concatenated views and retains up to 1,536 coordinates. Four-dimensional groups share normalized FIT-only Lloyd dictionaries with 1–6 bits and a zero-bit mean option. Dynamic programming minimizes measured FIT distortion over these options at the exact payload. Optimality applies only to this allocation problem and the enumerated prediction grid.

D tests reference shares 37.5%, 50% and 62.5% of the post-header rate, each with a six-bit scalar or four six-bit block estimates over −16…47. Bilinear latent warping samples the decoded reference at x+d/8. A separate PCA and product quantizer fits each right residual. The complete search and packet digests are in results/allocation.json. Packet fields are integer indices, packed into bytes and parsed again. Codecs and rates are fixed operating points known to both ends. No adaptive codec identifier is sent.

| Task/rate | Codec | D₀ header | Phase | Left or joint | Disparity | Right or residual | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B256 | U | 0 | 0 | 128 | 0 | 128 | 256 |
| B256 | P/S/O | 0 | 3 | 126 | 0 | 127 | 256 |
| B256 | J | 0 | 0 | 256 | 0 | 0 | 256 |
| B256 | D | 0 | 0 | 160 | 6 | 90 | 256 |
| B512 | U | 0 | 0 | 256 | 0 | 256 | 512 |
| B512 | P/S/O | 0 | 3 | 254 | 0 | 255 | 512 |
| B512 | J | 0 | 0 | 512 | 0 | 0 | 512 |
| B512 | D | 0 | 0 | 320 | 6 | 186 | 512 |
| B1024 | U | 0 | 0 | 512 | 0 | 512 | 1024 |
| B1024 | P/S/O | 0 | 3 | 510 | 0 | 511 | 1024 |
| B1024 | J | 0 | 0 | 1024 | 0 | 0 | 1024 |
| B1024 | D | 0 | 0 | 640 | 6 | 378 | 1024 |
| C256 | U | 4 | 0 | 126 | 0 | 126 | 256 |
| C256 | P/S/O | 4 | 3 | 124 | 0 | 125 | 256 |
| C256 | J | 4 | 0 | 252 | 0 | 0 | 256 |
| C256 | D | 4 | 0 | 158 | 6 | 88 | 256 |
| C512 | U | 4 | 0 | 254 | 0 | 254 | 512 |
| C512 | P/S/O | 4 | 3 | 252 | 0 | 253 | 512 |
| C512 | J | 4 | 0 | 508 | 0 | 0 | 512 |
| C512 | D | 4 | 0 | 318 | 6 | 184 | 512 |
| C1024 | U | 4 | 0 | 510 | 0 | 510 | 1024 |
| C1024 | P/S/O | 4 | 3 | 508 | 0 | 509 | 1024 |
| C1024 | J | 4 | 0 | 1020 | 0 | 0 | 1024 |
| C1024 | D | 4 | 0 | 638 | 6 | 376 | 1024 |

C uses canonical physical scenes only. Full-frame source ZNCC searches 0…160. D₀=8 floor(median/8), capped at 120, shifts the right crop left by D₀. All codecs pay four bits for D₀/8. Because D₀ is a multiple of eight, (d−D₀) mod 8 = d mod 8 exactly. GT is used only for evaluation eligibility, masks, oracle diagnostics and held-out calibration targets. An eight-pixel grid and greedy farthest-point selection give eight crops per scene, with overlap in small scenes. Context is at least 32 pixels. Both the full crop and evaluated interior have ≥60% valid non-occluded coverage. All scored disparities lie in −16…47 after the shift. This restricts generalization to eligible windows.

B and C score the same full-support rectangle x=51…107 and y=4…123 for all decoders. The primary mask includes every non-occluded valid pixel there. Texture uses the upper half of absolute horizontal luma gradient within that mask. Boundary uses Euclidean distance ≤3 to either endpoint of a valid horizontal or vertical disparity jump >2 px. Bad-2 uses strict absolute error >2. Inverse-depth MSE in m⁻² scales disparity MSE by [1000/(f·baseline_mm)]² using scene calibration. The additive principal-point offset cancels.

Direct matching correlates 3×3 patches of channel-centered received latents at integer shifts −3…6, refines the peak, multiplies by eight, adds signaled k and interpolates to pixel resolution. All matchers add the received D₀. Field reads the predictive disparity symbol itself. For each rate, codec and decoder, an affine least-squares mapping of absolute prediction to true disparity is fitted on non-occluded pixels from all other images in B or all other physical scenes in C. The same mapping scores all strata. Calibrated results measure cross-validation performance. Applying such a mapping in deployment requires representative labeled calibration data.

## Equal-bit results

MSE is in squared pixels. Each physical unit pools errors by pixel count and the headline averages the units equally. For the strongest comparison, both sides take their best mean across raw and calibrated decoders at each rate, excluding the oracle. This favors the candidate relative to fixing its decoder in advance. Baseline identity is fixed across 10,000 paired scene bootstrap samples, seed 61. Intervals are percentile intervals conditional on those choices and fitted predictions. The small DEV sample and decoder selection limit inference.

| Bits | P decoder | P MSE | Best | Best MSE | Gain | 95% CI | Wins | Best excluding field | Gain | Best direct | Gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | P/raft/raw | 231.403 | D/field/raw | 81.854 | -182.70% | -425.40% to -48.00% | 1/8 | D/raft/raw | -176.26% | D/direct/raw | -96.34% |
| 512 | P/direct/cal | 244.892 | D/field/raw | 81.854 | -199.18% | -488.13% to -45.39% | 0/8 | D/raft/raw | -182.01% | D/direct/raw | -116.96% |
| 1024 | P/direct/cal | 198.946 | D/field/raw | 81.854 | -143.05% | -363.80% to -26.45% | 0/8 | D/raft/raw | -112.88% | D/direct/raw | -100.68% |

| Bits | Physical scene | P MSE | Best baseline MSE | Gain |
| --- | --- | --- | --- | --- |
| 256 | Adirondack | 475.911 | 46.3886 | -925.92% |
| 256 | ArtL | 96.6702 | 97.6247 | 0.98% |
| 256 | Jadeplant | 565.464 | 115.211 | -390.81% |
| 256 | Motorcycle | 166.581 | 87.7797 | -89.77% |
| 256 | Piano | 56.3777 | 26.4855 | -112.86% |
| 256 | Pipes | 293.988 | 213.982 | -37.39% |
| 256 | Playtable | 57.7853 | 50.6769 | -14.03% |
| 256 | Shelves | 138.444 | 16.6833 | -729.83% |
| 512 | Adirondack | 173.368 | 46.3886 | -273.73% |
| 512 | ArtL | 117.965 | 97.6247 | -20.84% |
| 512 | Jadeplant | 984.806 | 115.211 | -754.79% |
| 512 | Motorcycle | 163.055 | 87.7797 | -85.75% |
| 512 | Piano | 68.364 | 26.4855 | -158.12% |
| 512 | Pipes | 251.587 | 213.982 | -17.57% |
| 512 | Playtable | 128.245 | 50.6769 | -153.06% |
| 512 | Shelves | 71.7459 | 16.6833 | -330.05% |
| 1024 | Adirondack | 117.243 | 46.3886 | -152.74% |
| 1024 | ArtL | 118.561 | 97.6247 | -21.45% |
| 1024 | Jadeplant | 774.353 | 115.211 | -572.12% |
| 1024 | Motorcycle | 137.691 | 87.7797 | -56.86% |
| 1024 | Piano | 58.3997 | 26.4855 | -120.50% |
| 1024 | Pipes | 219.702 | 213.982 | -2.67% |
| 1024 | Playtable | 109.514 | 50.6769 | -116.10% |
| 1024 | Shelves | 56.1049 | 16.6833 | -236.29% |

B has exact synthetic translations. The source estimator recovers every rounded scalar, so the deployable and oracle packet streams coincide. The predictive field alone has zero error. Relative gain against zero is undefined.

### Stage B decoder results

| Bits | Codec | Decoder | nocc raw | nocc cal |
| --- | --- | --- | --- | --- |
| 256 | D | direct | 55.7326 | 38.2671 |
| 256 | D | field | 0 | 0 |
| 256 | D | raft | 6.11499 | 5.96437 |
| 256 | D | zncc | 232.446 | 76.6916 |
| 256 | P | direct | 201.524 | 69.9786 |
| 256 | P | raft | 64.9919 | 41.0328 |
| 256 | P | zncc | 244.788 | 74.8678 |
| 256 | O | direct | 201.524 | 69.9786 |
| 256 | O | raft | 64.9919 | 41.0328 |
| 256 | O | zncc | 244.788 | 74.8678 |
| 256 | S | direct | 239.207 | 75.2261 |
| 256 | S | raft | 116.811 | 57.218 |
| 256 | S | zncc | 305.435 | 80.3954 |
| 256 | U | direct | 275.699 | 75.9774 |
| 256 | U | raft | 150.598 | 59.0535 |
| 256 | U | zncc | 315.254 | 80.3059 |
| 256 | J | direct | 129.935 | 82.504 |
| 256 | J | raft | 59.3868 | 58.6753 |
| 256 | J | zncc | 268.132 | 85.5035 |
| 512 | D | direct | 35.4275 | 26.996 |
| 512 | D | field | 0 | 0 |
| 512 | D | raft | 1.38315 | 1.32119 |
| 512 | D | zncc | 227.564 | 76.4068 |
| 512 | P | direct | 160.901 | 64.0189 |
| 512 | P | raft | 152.087 | 58.959 |
| 512 | P | zncc | 240.244 | 74.3501 |
| 512 | O | direct | 160.901 | 64.0189 |
| 512 | O | raft | 152.087 | 58.959 |
| 512 | O | zncc | 240.244 | 74.3501 |
| 512 | S | direct | 217.159 | 72.751 |
| 512 | S | raft | 135.214 | 53.7671 |
| 512 | S | zncc | 307.709 | 81.0807 |
| 512 | U | direct | 241.193 | 73.2913 |
| 512 | U | raft | 194.095 | 67.2104 |
| 512 | U | zncc | 313.448 | 80.8197 |
| 512 | J | direct | 130.185 | 80.0451 |
| 512 | J | raft | 45.2664 | 43.7987 |
| 512 | J | zncc | 287.272 | 85.4338 |
| 1024 | D | direct | 30.7868 | 24.4279 |
| 1024 | D | field | 0 | 0 |
| 1024 | D | raft | 2.05193 | 1.97843 |
| 1024 | D | zncc | 226.374 | 76.8715 |
| 1024 | P | direct | 93.7614 | 51.7613 |
| 1024 | P | raft | 122.241 | 55.9076 |
| 1024 | P | zncc | 238.458 | 75.202 |
| 1024 | O | direct | 93.7614 | 51.7613 |
| 1024 | O | raft | 122.241 | 55.9076 |
| 1024 | O | zncc | 238.458 | 75.202 |
| 1024 | S | direct | 172.874 | 68.4156 |
| 1024 | S | raft | 188.342 | 65.1707 |
| 1024 | S | zncc | 312.237 | 82.2158 |
| 1024 | U | direct | 188.926 | 68.916 |
| 1024 | U | raft | 273.693 | 73.1531 |
| 1024 | U | zncc | 315.606 | 81.8335 |
| 1024 | J | direct | 114.117 | 72.6033 |
| 1024 | J | raft | 30.8937 | 30.6105 |
| 1024 | J | zncc | 297.532 | 85.2208 |

### Stage B monocular quality

RGB MSE and LPIPS cover each entire reconstructed 128² view. Aligned latent MSE compares the right reconstruction after a k/8 bilinear sampling correction to the original k=0 latent, with border replication. This includes interpolation and representation shift. Native right MSE uses its own phase reference and isolates quantization. Deltas compare P with the named row. LPIPS uses absolute units and MSE uses relative change. Matching tests absolute magnitudes.

| Bits | Key | RGB L | LPIPS L | RGB R | LPIPS R | Latent L | Latent R | Native R | Δ RGB L | Δ LPIPS L | Δ RGB R | Δ LPIPS R | Δ Latent L | Δ Latent R | Match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | U | 0.0341786 | 0.776547 | 0.0342593 | 0.768475 | 11.8752 | 11.8577 | 11.8577 | -0.06% | 0.000801114 | 0.17% | 0.00137011 | 0.15% | 3.80% | yes |
| 256 | P | 0.0341568 | 0.777348 | 0.0343171 | 0.769845 | 11.893 | 12.3084 | 11.8625 | 0.00% | 0 | 0.00% | 0 | 0.00% | 0.00% | yes |
| 256 | S | 0.0341568 | 0.777348 | 0.0343037 | 0.769949 | 11.893 | 12.3009 | 11.8764 | 0.00% | 0 | 0.04% | -0.000103209 | 0.00% | 0.06% | yes |
| 256 | O | 0.0341568 | 0.777348 | 0.0343171 | 0.769845 | 11.893 | 12.3084 | 11.8625 | 0.00% | 0 | 0.00% | 0 | 0.00% | 0.00% | yes |
| 256 | J | 0.0357487 | 0.706743 | 0.0362299 | 0.705565 | 11.8699 | 11.8945 | 11.8945 | -4.45% | 0.0706051 | -5.28% | 0.0642799 | 0.19% | 3.48% | no |
| 256 | D | 0.0339443 | 0.750959 | 0.0246693 | 0.696252 | 11.5115 | 10.2014 | 10.2014 | 0.63% | 0.026389 | 39.11% | 0.0735928 | 3.31% | 20.65% | no |
| 512 | U | 0.0330892 | 0.687645 | 0.0329416 | 0.68053 | 10.5428 | 10.5434 | 10.5434 | 0.04% | 0.00094971 | 1.31% | 0.000939757 | 0.23% | 10.99% | no |
| 512 | P | 0.0331039 | 0.688595 | 0.0333739 | 0.681469 | 10.5671 | 11.7018 | 10.5486 | 0.00% | 0 | 0.00% | 0 | 0.00% | 0.00% | yes |
| 512 | S | 0.0331039 | 0.688595 | 0.0329424 | 0.68217 | 10.5671 | 11.6816 | 10.5538 | 0.00% | 0 | 1.31% | -0.000700867 | 0.00% | 0.17% | yes |
| 512 | O | 0.0331039 | 0.688595 | 0.0333739 | 0.681469 | 10.5671 | 11.7018 | 10.5486 | 0.00% | 0 | 0.00% | 0 | 0.00% | 0.00% | yes |
| 512 | J | 0.0345949 | 0.622997 | 0.0346943 | 0.623082 | 10.6674 | 10.696 | 10.696 | -4.31% | 0.0655985 | -3.81% | 0.0583878 | -0.94% | 9.40% | no |
| 512 | D | 0.0327602 | 0.651589 | 0.0235113 | 0.600335 | 9.98992 | 8.88065 | 8.88065 | 1.05% | 0.0370063 | 41.95% | 0.0811346 | 5.78% | 31.77% | no |
| 1024 | U | 0.031688 | 0.582607 | 0.031455 | 0.57514 | 8.53408 | 8.56497 | 8.56497 | -0.02% | 0.000952477 | 0.88% | 0.00166586 | 0.14% | 26.22% | no |
| 1024 | P | 0.0316826 | 0.583559 | 0.0317327 | 0.576806 | 8.54606 | 10.8111 | 8.54943 | 0.00% | 0 | 0.00% | 0 | 0.00% | 0.00% | yes |
| 1024 | S | 0.0316826 | 0.583559 | 0.0315112 | 0.577644 | 8.54606 | 10.7971 | 8.56077 | 0.00% | 0 | 0.70% | -0.000837697 | 0.00% | 0.13% | yes |
| 1024 | O | 0.0316826 | 0.583559 | 0.0317327 | 0.576806 | 8.54606 | 10.8111 | 8.54943 | 0.00% | 0 | 0.00% | 0 | 0.00% | 0.00% | yes |
| 1024 | J | 0.0331235 | 0.543145 | 0.0328771 | 0.540736 | 8.8635 | 8.88534 | 8.88534 | -4.35% | 0.0404143 | -3.48% | 0.0360697 | -3.58% | 21.67% | no |
| 1024 | D | 0.0311773 | 0.542557 | 0.0222303 | 0.505366 | 7.73577 | 6.83375 | 6.83375 | 1.62% | 0.0410029 | 42.75% | 0.07144 | 10.47% | 58.20% | no |

### Stage C decoder results

| Bits | Codec | Decoder | nocc raw | nocc cal | texture raw | texture cal | boundary raw | boundary cal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | D | direct | 117.857 | 144.963 | 106.235 | 134.513 | 165.89 | 214.163 |
| 256 | D | field | 81.854 | 90.8898 | 68.5744 | 77.5765 | 130.425 | 149.382 |
| 256 | D | raft | 83.7617 | 93.231 | 70.3441 | 79.9498 | 131.394 | 151.405 |
| 256 | D | zncc | 347.623 | 305.968 | 322.063 | 294.625 | 349.268 | 391.49 |
| 256 | P | direct | 309.656 | 259.385 | 311.697 | 264.184 | 323.267 | 355.717 |
| 256 | P | raft | 231.403 | 277.646 | 220.618 | 268.132 | 246.5 | 335.068 |
| 256 | P | zncc | 465.749 | 327.545 | 444.308 | 320.005 | 456.761 | 417.627 |
| 256 | O | direct | 292.854 | 244.052 | 298.747 | 249.602 | 323.904 | 338.29 |
| 256 | O | raft | 244.635 | 234.556 | 228.794 | 224.591 | 273.871 | 247.833 |
| 256 | O | zncc | 454.373 | 320.348 | 436.117 | 312.832 | 448.826 | 407.855 |
| 256 | S | direct | 306.879 | 281.407 | 306.057 | 282.098 | 322.71 | 374.334 |
| 256 | S | raft | 334.128 | 239.636 | 327.877 | 232.87 | 356.067 | 317.094 |
| 256 | S | zncc | 468.287 | 337.733 | 441.178 | 328.641 | 449.944 | 423.263 |
| 256 | U | direct | 268.45 | 259.797 | 267.885 | 259.586 | 316.004 | 364.648 |
| 256 | U | raft | 548.587 | 290.647 | 548.058 | 285.133 | 510.964 | 344.538 |
| 256 | U | zncc | 442.532 | 321.736 | 423.833 | 313.983 | 469.917 | 422.832 |
| 256 | J | direct | 258.128 | 209.176 | 247.283 | 203.559 | 270.446 | 289.089 |
| 256 | J | raft | 219.927 | 108.652 | 212.34 | 103.801 | 244.132 | 185.436 |
| 256 | J | zncc | 446.493 | 305.265 | 423.013 | 295.627 | 446.336 | 407.632 |
| 512 | D | direct | 112.874 | 138.311 | 101.155 | 127.191 | 160.866 | 206.56 |
| 512 | D | field | 81.854 | 90.8898 | 68.5744 | 77.5765 | 130.425 | 149.382 |
| 512 | D | raft | 86.8394 | 103.602 | 72.7106 | 89.6872 | 130.961 | 159.948 |
| 512 | D | zncc | 370.982 | 312.248 | 346.929 | 302.001 | 370.294 | 401.945 |
| 512 | P | direct | 284.21 | 244.892 | 269.825 | 238.664 | 289.77 | 318.207 |
| 512 | P | raft | 277.193 | 353.968 | 275.588 | 352.677 | 303.204 | 429.547 |
| 512 | P | zncc | 462.409 | 326.198 | 435.643 | 317.626 | 450.297 | 414.853 |
| 512 | O | direct | 272.145 | 238.738 | 264.082 | 235.736 | 270.947 | 312.318 |
| 512 | O | raft | 230.31 | 304.153 | 227.321 | 303.215 | 198.14 | 336.489 |
| 512 | O | zncc | 461.522 | 324.894 | 441.504 | 317.956 | 449.27 | 412.933 |
| 512 | S | direct | 295.415 | 264.226 | 284.316 | 260.883 | 293.987 | 345.812 |
| 512 | S | raft | 410.506 | 226.352 | 404.122 | 221.392 | 393.266 | 306.089 |
| 512 | S | zncc | 461.105 | 329.878 | 441.623 | 322.63 | 448.134 | 419.308 |
| 512 | U | direct | 272.849 | 253.752 | 259.546 | 249.882 | 285.808 | 339.719 |
| 512 | U | raft | 193.22 | 234.155 | 194.383 | 232.938 | 236.736 | 331.577 |
| 512 | U | zncc | 461.854 | 325.228 | 434.548 | 317.636 | 459.831 | 413.634 |
| 512 | J | direct | 250.963 | 221.591 | 239.72 | 213.402 | 260.379 | 294.146 |
| 512 | J | raft | 205.935 | 112.231 | 200.291 | 111.082 | 233.036 | 193.553 |
| 512 | J | zncc | 460.333 | 316.811 | 443.727 | 309.738 | 436.955 | 411.825 |
| 1024 | D | direct | 99.1361 | 122.586 | 87.1491 | 111.154 | 136.259 | 176.958 |
| 1024 | D | field | 81.854 | 90.8898 | 68.5744 | 77.5765 | 130.425 | 149.382 |
| 1024 | D | raft | 93.4546 | 112.965 | 85.4063 | 105.66 | 139.52 | 173.969 |
| 1024 | D | zncc | 358.13 | 302.287 | 336.65 | 293.869 | 345.966 | 394.217 |
| 1024 | P | direct | 222.098 | 198.946 | 215.19 | 195.708 | 245.694 | 280.085 |
| 1024 | P | raft | 259.182 | 296.754 | 261.671 | 299.149 | 254.196 | 360.604 |
| 1024 | P | zncc | 469.564 | 329.534 | 443.072 | 320.297 | 450.375 | 413.877 |
| 1024 | O | direct | 222.223 | 200.606 | 212.559 | 197.557 | 236.071 | 276.531 |
| 1024 | O | raft | 175.368 | 207.607 | 176.958 | 209.753 | 203.76 | 285.081 |
| 1024 | O | zncc | 474.379 | 330.353 | 451.328 | 322.12 | 446.316 | 410.579 |
| 1024 | S | direct | 260.135 | 233.196 | 249.783 | 229.462 | 251.063 | 294.551 |
| 1024 | S | raft | 290.113 | 286.309 | 261.102 | 269.676 | 333.64 | 383.686 |
| 1024 | S | zncc | 470.577 | 333.578 | 454.055 | 326.993 | 460.667 | 413.737 |
| 1024 | U | direct | 218.627 | 208.837 | 213.635 | 207.683 | 223.454 | 272.891 |
| 1024 | U | raft | 412.892 | 350.209 | 408.795 | 348.677 | 531.074 | 436.842 |
| 1024 | U | zncc | 460.106 | 326.31 | 441.655 | 317.86 | 458.77 | 408.559 |
| 1024 | J | direct | 233.991 | 213.253 | 224.716 | 209.983 | 255.772 | 300.454 |
| 1024 | J | raft | 194.079 | 116.699 | 190.577 | 114.818 | 206.149 | 193.635 |
| 1024 | J | zncc | 461.143 | 319.329 | 443.931 | 311.881 | 450.187 | 419.392 |

Calibrated secondary metrics follow. The scene CSV retains both raw and calibrated values.

| Bits | Codec | Decoder | nocc Bad-2 | nocc inverse MSE | texture Bad-2 | texture inverse MSE | boundary Bad-2 | boundary inverse MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | D | direct | 78.01% | 0.00313747 | 76.70% | 0.0028758 | 80.17% | 0.00420553 |
| 256 | D | field | 60.21% | 0.00228588 | 57.52% | 0.00195489 | 72.38% | 0.00329483 |
| 256 | D | raft | 64.78% | 0.00235802 | 63.19% | 0.00203136 | 74.64% | 0.00336475 |
| 256 | D | zncc | 88.49% | 0.00572461 | 88.49% | 0.00525311 | 87.28% | 0.00560822 |
| 256 | P | direct | 86.14% | 0.00464653 | 85.94% | 0.00463824 | 85.87% | 0.00478582 |
| 256 | P | raft | 81.98% | 0.00423032 | 80.91% | 0.00401615 | 84.71% | 0.00419589 |
| 256 | P | zncc | 88.95% | 0.00562056 | 88.72% | 0.00536182 | 89.02% | 0.00604142 |
| 256 | O | direct | 86.02% | 0.00458165 | 86.26% | 0.00462926 | 86.06% | 0.00466426 |
| 256 | O | raft | 83.51% | 0.00379337 | 83.15% | 0.00360609 | 84.68% | 0.00390086 |
| 256 | O | zncc | 88.97% | 0.00559791 | 89.02% | 0.00532721 | 90.10% | 0.00595945 |
| 256 | S | direct | 87.24% | 0.00505537 | 87.53% | 0.00494801 | 86.72% | 0.00504117 |
| 256 | S | raft | 86.56% | 0.00383774 | 85.76% | 0.00354013 | 88.07% | 0.00422404 |
| 256 | S | zncc | 89.68% | 0.00598011 | 89.46% | 0.00557815 | 88.94% | 0.00599023 |
| 256 | U | direct | 87.38% | 0.00474127 | 87.13% | 0.00465286 | 87.41% | 0.00529138 |
| 256 | U | raft | 85.90% | 0.00448164 | 86.32% | 0.00430649 | 86.35% | 0.00441235 |
| 256 | U | zncc | 89.44% | 0.00563339 | 89.36% | 0.00534947 | 88.62% | 0.00595909 |
| 256 | J | direct | 85.97% | 0.00425151 | 85.58% | 0.00398495 | 87.58% | 0.0046385 |
| 256 | J | raft | 79.92% | 0.00267792 | 80.19% | 0.00250283 | 81.17% | 0.00359558 |
| 256 | J | zncc | 88.72% | 0.0056763 | 88.42% | 0.00528212 | 89.67% | 0.00603105 |
| 512 | D | direct | 72.30% | 0.00311254 | 70.91% | 0.00281693 | 79.07% | 0.00376046 |
| 512 | D | field | 60.21% | 0.00228588 | 57.52% | 0.00195489 | 72.38% | 0.00329483 |
| 512 | D | raft | 66.72% | 0.00246264 | 65.04% | 0.00209078 | 75.35% | 0.00343683 |
| 512 | D | zncc | 87.92% | 0.0056869 | 87.83% | 0.00523392 | 88.17% | 0.00571318 |
| 512 | P | direct | 85.60% | 0.00462529 | 85.69% | 0.00441766 | 85.59% | 0.00449386 |
| 512 | P | raft | 86.62% | 0.00536021 | 85.46% | 0.00522601 | 85.51% | 0.00506076 |
| 512 | P | zncc | 89.08% | 0.00579614 | 88.93% | 0.00544358 | 88.93% | 0.00594429 |
| 512 | O | direct | 84.80% | 0.00465576 | 85.23% | 0.00448893 | 85.84% | 0.00453871 |
| 512 | O | raft | 78.38% | 0.00514355 | 78.78% | 0.00509215 | 83.79% | 0.00461185 |
| 512 | O | zncc | 89.08% | 0.00584772 | 88.91% | 0.00548984 | 89.33% | 0.00579727 |
| 512 | S | direct | 86.31% | 0.00491273 | 86.54% | 0.00474978 | 86.13% | 0.0049606 |
| 512 | S | raft | 85.86% | 0.0034077 | 85.27% | 0.00316391 | 86.42% | 0.00364985 |
| 512 | S | zncc | 89.70% | 0.00592488 | 89.58% | 0.00558051 | 89.73% | 0.00589278 |
| 512 | U | direct | 86.27% | 0.00480896 | 86.14% | 0.00460816 | 87.01% | 0.00488117 |
| 512 | U | raft | 81.01% | 0.00420652 | 79.77% | 0.00392942 | 82.78% | 0.0049433 |
| 512 | U | zncc | 89.48% | 0.00585244 | 89.38% | 0.0054992 | 88.90% | 0.00580126 |
| 512 | J | direct | 86.78% | 0.00439475 | 86.33% | 0.0040885 | 87.44% | 0.00441741 |
| 512 | J | raft | 79.62% | 0.00268343 | 79.06% | 0.00254482 | 82.30% | 0.00347819 |
| 512 | J | zncc | 89.13% | 0.00575977 | 88.91% | 0.00547264 | 88.79% | 0.00588468 |
| 1024 | D | direct | 68.62% | 0.00299844 | 66.79% | 0.00270585 | 76.70% | 0.00345424 |
| 1024 | D | field | 60.21% | 0.00228588 | 57.52% | 0.00195489 | 72.38% | 0.00329483 |
| 1024 | D | raft | 65.01% | 0.00242483 | 62.86% | 0.00221189 | 75.17% | 0.00341124 |
| 1024 | D | zncc | 87.49% | 0.00562694 | 87.38% | 0.00527053 | 88.50% | 0.00572181 |
| 1024 | P | direct | 82.91% | 0.00391157 | 82.83% | 0.00374951 | 83.38% | 0.0042447 |
| 1024 | P | raft | 85.72% | 0.00642379 | 85.74% | 0.00653772 | 85.90% | 0.00506245 |
| 1024 | P | zncc | 89.29% | 0.00584142 | 89.15% | 0.00542146 | 89.27% | 0.0059079 |
| 1024 | O | direct | 82.76% | 0.00409278 | 82.96% | 0.00395342 | 83.44% | 0.00407358 |
| 1024 | O | raft | 80.69% | 0.00387628 | 81.24% | 0.00396477 | 82.96% | 0.00455058 |
| 1024 | O | zncc | 89.30% | 0.0059084 | 89.38% | 0.0055361 | 89.02% | 0.005852 |
| 1024 | S | direct | 84.32% | 0.00473538 | 84.33% | 0.00449035 | 84.05% | 0.00418217 |
| 1024 | S | raft | 85.55% | 0.00435849 | 85.57% | 0.00396169 | 85.60% | 0.00529301 |
| 1024 | S | zncc | 89.26% | 0.00595588 | 89.00% | 0.0056455 | 89.39% | 0.00585452 |
| 1024 | U | direct | 83.31% | 0.00425415 | 82.64% | 0.00411756 | 82.96% | 0.00389502 |
| 1024 | U | raft | 85.69% | 0.00662713 | 86.04% | 0.00652002 | 87.15% | 0.00700691 |
| 1024 | U | zncc | 88.92% | 0.00583302 | 88.57% | 0.00546229 | 88.90% | 0.00594594 |
| 1024 | J | direct | 85.66% | 0.00412002 | 85.33% | 0.00398075 | 87.13% | 0.00444516 |
| 1024 | J | raft | 84.18% | 0.00286315 | 83.41% | 0.00266645 | 84.90% | 0.00360699 |
| 1024 | J | zncc | 88.69% | 0.00587984 | 88.42% | 0.00553728 | 88.62% | 0.00604929 |

### Stage C monocular quality

RGB MSE and LPIPS cover each entire reconstructed 128² view. Aligned latent MSE compares the right reconstruction after a k/8 bilinear sampling correction to the original k=0 latent, with border replication. This includes interpolation and representation shift. Native right MSE uses its own phase reference and isolates quantization. Deltas compare P with the named row. LPIPS uses absolute units and MSE uses relative change. Matching tests absolute magnitudes.

| Bits | Key | RGB L | LPIPS L | RGB R | LPIPS R | Latent L | Latent R | Native R | Δ RGB L | Δ LPIPS L | Δ RGB R | Δ LPIPS R | Δ Latent L | Δ Latent R | Match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | U | 0.0285728 | 0.763625 | 0.0306792 | 0.761941 | 10.5736 | 10.498 | 10.498 | 0.04% | 0.000467287 | -0.66% | 0.000509625 | 0.24% | 2.44% | yes |
| 256 | P | 0.0285845 | 0.764093 | 0.0304783 | 0.76245 | 10.5986 | 10.7537 | 10.5485 | 0.00% | 0 | 0.00% | 0 | 0.00% | 0.00% | yes |
| 256 | S | 0.0285845 | 0.764093 | 0.0299156 | 0.763172 | 10.5986 | 10.8192 | 10.5169 | 0.00% | 0 | 1.88% | -0.000721818 | 0.00% | -0.61% | yes |
| 256 | O | 0.0285845 | 0.764093 | 0.030213 | 0.762804 | 10.5986 | 10.7641 | 10.5162 | 0.00% | 0 | 0.88% | -0.000353662 | 0.00% | -0.10% | yes |
| 256 | J | 0.0287823 | 0.693197 | 0.0280812 | 0.691728 | 10.7325 | 10.5639 | 10.564 | -0.69% | 0.0708955 | 8.54% | 0.0707223 | -1.25% | 1.80% | no |
| 256 | D | 0.0283732 | 0.741015 | 0.0214411 | 0.686329 | 10.2661 | 9.5805 | 9.5805 | 0.74% | 0.0230771 | 42.15% | 0.0761215 | 3.24% | 12.25% | no |
| 512 | U | 0.0273416 | 0.676244 | 0.0293373 | 0.683303 | 9.42549 | 9.33619 | 9.33619 | 0.02% | -0.000926738 | -0.13% | -0.000719293 | 0.14% | 7.89% | no |
| 512 | P | 0.0273466 | 0.675317 | 0.0293003 | 0.682583 | 9.43889 | 10.0729 | 9.39258 | 0.00% | 0 | 0.00% | 0 | 0.00% | 0.00% | yes |
| 512 | S | 0.0273466 | 0.675317 | 0.0295731 | 0.683419 | 9.43889 | 10.1396 | 9.39161 | 0.00% | 0 | -0.92% | -0.000835604 | 0.00% | -0.66% | yes |
| 512 | O | 0.0273466 | 0.675317 | 0.0290331 | 0.686023 | 9.43889 | 10.1259 | 9.3714 | 0.00% | 0 | 0.92% | -0.00343911 | 0.00% | -0.52% | yes |
| 512 | J | 0.0282618 | 0.61972 | 0.0276542 | 0.621895 | 9.66959 | 9.58655 | 9.58655 | -3.24% | 0.055597 | 5.95% | 0.0606881 | -2.39% | 5.07% | no |
| 512 | D | 0.0270431 | 0.642211 | 0.0220883 | 0.600841 | 8.91576 | 8.79265 | 8.79266 | 1.12% | 0.0331059 | 32.65% | 0.0817423 | 5.87% | 14.56% | no |
| 1024 | U | 0.0256339 | 0.569265 | 0.0285954 | 0.565078 | 7.62062 | 7.55301 | 7.55301 | 0.13% | 0.00109989 | -2.24% | 0.0074847 | 0.15% | 19.72% | no |
| 1024 | P | 0.0256665 | 0.570365 | 0.0279542 | 0.572563 | 7.63208 | 9.04269 | 7.59139 | 0.00% | 0 | 0.00% | 0 | 0.00% | 0.00% | yes |
| 1024 | S | 0.0256665 | 0.570365 | 0.0287917 | 0.571222 | 7.63208 | 9.09336 | 7.57494 | 0.00% | 0 | -2.91% | 0.00134044 | 0.00% | -0.56% | yes |
| 1024 | O | 0.0256665 | 0.570365 | 0.0278015 | 0.57014 | 7.63208 | 9.18575 | 7.57558 | 0.00% | 0 | 0.55% | 0.00242323 | 0.00% | -1.56% | yes |
| 1024 | J | 0.0272378 | 0.547225 | 0.0266908 | 0.545449 | 8.06538 | 7.97475 | 7.97475 | -5.77% | 0.0231396 | 4.73% | 0.0271138 | -5.37% | 13.39% | no |
| 1024 | D | 0.0255127 | 0.529556 | 0.020406 | 0.521093 | 6.8939 | 7.35958 | 7.35958 | 0.60% | 0.0408086 | 36.99% | 0.0514696 | 10.71% | 22.87% | no |

## Failure analysis

The aligned phase wins on both unquantized matchers. Its advantage is less regular on RAFT. For the same 32 images, fitted amplitudes below compare the reference, the altered absolute phase and the tight crop. The weak RAFT harmonic and changing coefficients do not establish invariance of the entire curve.

| Matcher | 32 px, a=0 | 32 px, a=3 | Tight, a=0 |
| --- | --- | --- | --- |
| zncc | 16.4134 | 15.7615 | 16.1062 |
| raft | 0.0405677 | 0.0565848 | 0.0356585 |

At 256 bits on synthetic translations, raw RAFT MSE drops from 150.60 to 64.99 px² with phase alignment. Predictive coding reaches 6.11 px². Its transmitted scalar identifies the whole synthetic displacement, while k alone identifies only a residue class. Real scenes contain multiple depths, so a single phase cannot align every local correspondence.

D wins all three real rates. Its scalar is identical across rates because the selected six-bit field is unchanged. Even excluding the field-only decoder, D with RAFT beats P at all rates. D also has better right-view RGB fidelity. At 256 bits the candidate’s right MSE is 42.15% higher and its LPIPS is 0.0761 higher. These large imbalances prevent attributing the observed disparity gaps solely to sampling phase.

Restricting the comparison to alternatives meeting every monocular tolerance leaves U and S at 256 bits and only S at the two higher rates. The matched subset crosses 10% at only one real rate. Its intervals include substantial uncertainty. The separate non-field and direct-only comparisons retain all competing codecs. None of these sensitivity analyses changes G6–G8.

| Bits | Subset | Comparator | Gain | 95% CI | Wins |
| --- | --- | --- | --- | --- | --- |
| 256 | Image or latent | D/raft/raw | -176.26% | -405.32% to -44.46% | 0/8 |
| 256 | Direct | D/direct/raw | -96.34% | -211.64% to -8.70% | 3/8 |
| 256 | Matched | S/raft/cal | 3.44% | -79.84% to 34.78% | 3/8 |
| 512 | Image or latent | D/raft/raw | -182.01% | -464.39% to -34.57% | 0/8 |
| 512 | Direct | D/direct/raw | -116.96% | -271.93% to -17.06% | 1/8 |
| 512 | Matched | S/raft/cal | -8.19% | -55.58% to 2.70% | 2/8 |
| 1024 | Image or latent | D/raft/raw | -112.88% | -351.67% to 2.45% | 1/8 |
| 1024 | Direct | D/direct/raw | -100.68% | -272.58% to -7.86% | 2/8 |
| 1024 | Matched | S/direct/cal | 14.69% | 4.37% to 23.49% | 5/8 |

The restricted predictive search selects its largest reference share at every rate. A wider search might improve it. Heavy crop overlap in ArtL and the source-derived coarse offset limit claims about full-frame performance. Only eight physical scenes are independent, and results apply to this development split and frozen implementation.

## Execution and audit

Device 2 only. Total synchronized GPU-stage wall time 286.858793 s, including pilot and retries. Maximum PyTorch reserved memory 1442 MiB, allocator cap 2,700 MiB. These counters exclude driver overhead. GPU-free CPU fitting and scoring are outside the GPU clock. The initial decoder attempt stopped on a CPU/GPU grid mismatch. The corrected run uses device-local grids.

Pilot RAFT batch 64 took 0.030687 s. Four direct-index tests gave maximum absolute differences [0.0, 0.0, 0.0, 0.0]. For two context crops fp16 versus fp32 RGB MAE was 0.00027707903, maximum 0.022306681. Reconstruction MSE was 0.0018261349 versus 0.0018256682. These checks support similar average distortion, with local numerical differences.

A second audit directly encodes all 256 pairs for each of four images, in batches of eight. Maximum difference against q indexing was zero across 1,024 pairs. All 39 distinct contexts per image were also rerun in fp32, retaining the same matcher precision.

| Image | RGB MAE | fp16 MSE | fp32 MSE | ZNCC fp16 | ZNCC fp32 | RAFT fp16 | RAFT fp32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.000286913 | 0.00152404 | 0.00152377 | 24.415 | 24.3873 | 0.0697355 | 0.0684863 |
| 1 | 0.000157954 | 0.00247365 | 0.00247404 | 12.2907 | 12.2997 | 0.0367751 | 0.0369404 |
| 2 | 0.000211852 | 0.00403826 | 0.00403877 | 16.452 | 16.4488 | 0.0386885 | 0.0385577 |
| 3 | 0.000449297 | 0.0111221 | 0.0111228 | 18.0009 | 17.9894 | 0.0713249 | 0.070928 |

The Python audit hook is installed by the first import of each entry point. See results/holdout_guard_log.json for blocked attempts. All data come from the two OI manifests and the eight canonical Middlebury DEV records. No confirmation experiment was performed.

From this directory use the specified frozen_visual_py310 Python with -B. Run models.py for the pilot, run_stage_a.py for the mechanism, precision.py for the expanded numerical audit, then run_stage_bc.py for transmission and reporting. Run verify.py to check the tables, OLS fits, packet hashes, bootstrap, finite values and runtime. Runtime accounting is cumulative. Per-image and per-crop logs are local. The A table averages by split and cell. B/C crop columns ending in sse, bad and inv are sums, with corresponding counts. Empty boundary crops contribute zero count. Calibration sufficient statistics are n, sx, sy, sxx and sxy.

