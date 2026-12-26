# Wave 3 · MIMO packet ordering and source routing

[Figure 5 (PDF)](../figures/fig5_wave3_clinchers.pdf) · [300 DPI PNG](../figures/fig5_wave3_clinchers.png) · [4B data](../results/exp4b_tele_matryoshka_mimo.json) · [5B data](../results/exp5b_orthoroute_dissection.json) · [Reproduction](../README.md)

## 4B · The ordered prefix advantage survives spectrum matching

**Keep equal weights for the tested training distribution.** The ordered equal-weight model beat random subsets given the same pre-mask singular spectra, including +0.747 dB [0.695, 0.802] on strongly correlated MIMO and +0.877 [0.830, 0.930] on Rician. The balanced-channel cost persisted with capacity-gap training. Telescoping trailed Standard by 0.790 dB [0.748, 0.833] and equal weights by 0.082 dB [0.055, 0.109] on balanced modes.

Mean PSNR in dB, averaged equally over the three datasets and SNRs of 5, 12 and 20 dB. The last column is telescoping minus equal prefix with a paired 95% interval. “Matched” uses spectrum-matched random subsets. “Random” uses the original Rayleigh training distribution.

| Channel | Standard | Random | Agnostic | Equal | Matched | Tele | Tele − Equal |
|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced | 23.592 | 22.843 | 23.487 | 22.884 | 22.204 | 22.802 | −0.082 [−0.109, −0.055] |
| Moderate | 23.952 | 23.009 | 23.317 | 23.376 | 22.552 | 23.187 | −0.189 [−0.214, −0.164] |
| Near rank 2 | 23.261 | 22.794 | 23.136 | 23.279 | 22.549 | 23.145 | −0.134 [−0.153, −0.116] |
| Near rank 1 | 20.981 | 22.131 | 22.298 | 22.641 | 22.168 | 22.617 | −0.023 [−0.033, −0.014] |
| Fixed first gain, moderate | 22.837 | 22.223 | 22.422 | 22.568 | 21.945 | 22.425 | −0.143 [−0.161, −0.126] |
| Fixed first gain, near rank 1 | 20.499 | 21.489 | 21.734 | 21.875 | 21.451 | 21.851 | −0.024 [−0.033, −0.015] |
| Rayleigh | 23.903 | 22.987 | 23.299 | 23.341 | 22.528 | 23.161 | −0.181 [−0.206, −0.156] |
| Kronecker ρ = 0.70 | 23.451 | 22.702 | 22.894 | 23.280 | 22.441 | 23.079 | −0.201 [−0.220, −0.182] |
| Kronecker ρ = 0.92 | 22.166 | 22.123 | 22.295 | 22.856 | 22.109 | 22.713 | −0.143 [−0.156, −0.130] |
| Rician K = 10 dB | 23.035 | 22.506 | 22.641 | 23.263 | 22.385 | 23.053 | −0.210 [−0.226, −0.193] |
| Keyhole | 20.488 | 22.180 | 22.374 | 22.312 | 22.053 | 22.342 | +0.031 [0.021, 0.040] |

Keyhole was the single family where telescoping beat equal weights in mean PSNR. Agnostic prefix still scored higher. On normalized near rank 1, telescoping lowered LPIPS from 0.6489 to 0.6444 while DINOv2 cosine fell from 0.5074 to 0.5001. Quality rankings depend on the metric.

**Ordering intervention.** At normalized near rank 1, shuffling the mode gains while preserving packet identity and the true reliability cost 5.74 dB for equal prefix, 4.77 for telescoping and 1.35 for matched random subsets. All balanced costs were exactly zero. The prefix models depend strongly on the intended assignment. Random masks can also discard strong modes. The matched comparison therefore estimates the combined value of keeping the strongest modes and training ordered packet roles. It cannot isolate packet semantics at fixed surviving SNR.

**Training and replay.** Both new 304,544-parameter codecs used the Wave 2 initialization seed 4412, 4,000 COCO train crops of 120 × 120, 2,500 AdamW updates of 24 images, and the same Rayleigh SVD bank (seed 8123). The exponent was uniform on [0.35, 4.5], followed by normalization to squared singular values summing to four. SNR was uniform from 4 to 20 dB. One encoder call fed four noisy decodes per sample. Random masks used one permutation with subset sizes 1 through 4 and equal losses. Telescoping used the sorted pre-mask SINRs and normalized successive log-capacity differences, with a full-prefix fallback at zero total signal. The log base cancels. The balanced limit indeed gives full weight to the complete packet set, but exactly balanced spectra have probability zero under continuous training. Shared parameters still face a trade-off.

The four original checkpoints replayed the Wave 2 equal-power and shuffled scores on all 108 rows. This includes the nine requested spectra and physical channels plus three fixed-first-gain checks. Balanced appears in both controlled families and is shown once above. All evaluation images were 256 × 256 with four packets of 1,365 complex symbols, the integer approximation to 1/12 symbol per pixel.

## 5B · Routing helps both receivers, but they prefer different power policies

**For DDIM, use the joint transform with equal power and calibration-only inversion.** It won on mean LPIPS in 23 of 27 channel, SNR and dataset combinations. Relative to natural energy, it reduced LPIPS by **0.0270 [0.0233, 0.0309]** and raised DINOv2 cosine by **0.0454 [0.0389, 0.0520]**. Mean PSNR rose from 17.120 to 17.402 dB. Exact inverse scales improved LPIPS further to 0.3937 and won 25 of 27 combinations. Natural energy won the other two, both at 0 dB on Kronecker ρ = 0.85 for ImageNet and COCO. Win counts compare means and do not imply significance in each cell.

**For Wiener PSNR, first account for band variance.** Closed-form MMSE power led the original comparison in 23 of 27 settings, gaining 0.428 dB [0.399, 0.460] over natural energy with exact scales. With calibrated receiver scales alone, its gain fell to 0.196 dB [0.128, 0.252]. Giving the natural route a band-aware prior reduced the exact-scale MMSE advantage to 0.025 dB [0.006, 0.045]. Spatial Haar with a band-aware prior achieved the highest mean PSNR at 19.565 dB and won 19 of 27 settings under that receiver. The MMSE policy averaged 2.24, 2.70 and 3.32 active modes at 0, 6 and 12 dB. Mode shutdown and unequal scaling change together, so their individual effects remain unresolved.

Each column averages three datasets, Rayleigh, Kronecker ρ = 0.85 and Rician K = 10 dB, and 0, 6 and 12 dB. Main columns assume exact relative scales for the two rescaled policies. “Cal” uses only calibration scales. “Prior” changes Wiener shrinkage for unscaled routes. PSNR is in dB.

| Mapping | Wiener PSNR | Wiener cal | Wiener prior | DDIM PSNR | DDIM LPIPS ↓ | DDIM cal LPIPS ↓ | DDIM DINO ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Identity | 15.697 | 15.697 | 15.751 | 15.525 | 0.5043 | 0.5043 | 0.3204 |
| Random orthogonal | 16.055 | 16.055 | 16.105 | 16.186 | 0.4763 | 0.4763 | 0.3327 |
| Channel PCA | 17.419 | 17.419 | 17.447 | 17.131 | 0.4664 | 0.4664 | 0.3700 |
| Spatial Haar | 19.163 | 19.163 | **19.565** | 17.300 | 0.4368 | 0.4368 | 0.4009 |
| Joint, equal power | 18.982 | 18.779 | 18.982 | **17.677** | **0.3937** | **0.4034** | **0.4584** |
| Joint, natural | 19.026 | 19.026 | 19.429 | 17.120 | 0.4304 | 0.4304 | 0.4070 |
| Joint, MMSE power | **19.454** | **19.222** | 19.454 | 17.054 | 0.4371 | 0.4459 | 0.3959 |
| Joint, reversed | 12.906 | 12.906 | 13.407 | 13.057 | 0.6286 | 0.6286 | 0.2061 |

**Ordering and spreading.** Natural routing beat raw identity in all 27 paired intervals for both Wiener PSNR and DDIM LPIPS. It gained 3.330 dB [3.081, 3.607] and reduced LPIPS by 0.0739 [0.0644, 0.0844]. Against random spreading, those advantages were 2.971 dB [2.775, 3.175] and 0.0460 [0.0393, 0.0526]. Against reversed mapping they grew to 6.120 dB [5.781, 6.477] and 0.1983 [0.1831, 0.2140]. Compared with spatial Haar alone, the joint natural route lost 0.136 dB [0.102, 0.171] on Wiener and reduced DDIM LPIPS by only 0.0064 [0.0024, 0.0103].

**What the basis test isolates.** Each 2 × 2 tile contains four VAE channels. The joint transform reuses the Wave 2 separable Haar × channel PCA matrix with rows ranked by empirical second moment on 240 disjoint COCO train images. “JointKLT” is the experiment label. This is a constrained separable basis, with no unrestricted 16-dimensional covariance eigensolve. Spatial Haar and the joint route send the same four-dimensional low-pass subspace on mode 1. Their first-mode projection matrices differ by at most 1.23 × 10⁻⁸ in FP32. PCA rotates that subspace and the joint ordering regroups the remaining high-pass coefficients. This helps explain why spatial Haar alone is competitive. Reversing the four bands also reverses natural energy, so its effect combines assignment and power.

The pooled calibration shares were 60.29%, 20.41%, 12.38% and 6.91%. Averaging after per-image total-power normalization gives 58.62%, 21.30%, 12.83% and 7.25%. The latter fractions, multiplied by four, define the joint source weights for the MMSE allocation. The single seeded random orthogonal draw had normalized shares of 22.64%, 32.66%, 22.48% and 22.22%. Exact equalization requires the explicit scaling control.

**Power and receiver information.** All mappings spend four units of total power per channel use across the four modes and 1/32 complex symbol per pixel. Each image uses one physical matrix, the singular values of H/2 and a common noise tensor across methods and receivers. The equal-power policy enforces one unit per mode per image. Closed-form MMSE uses the nonnegative active-set solution with the same total and can switch off weak modes. Those modes receive zero Wiener gain or a pure-noise DDIM initialization. This allocation optimizes a diagonal latent distortion model. Decoded image quality is a separate objective.

For the two rescaled policies, exact inversion assumes three independent relative band-energy ratios at the receiver with no symbol charge. Treat those numbers as an informed control. The `blind_` results instead invert using COCO-average ratios, requiring no per-image scale information. Both use the same calibrated global RMS as the natural routes. In the JSON, `calibration_power` describes input bands and `p1` through `p4` describe actual transmitted powers. The main Wiener receiver replicates the Wave 2 unit-power shrinkage on unscaled routes and uses the configured transmitted powers for rescaled routes. The `prior_` control uses each unscaled band's calibrated power. Four-step DDIM normalizes the input per mode, selects one noise-matched entry time per image and runs the empty-prompt UNet without subsequent measurement projection.

## Sampling, execution and checks

- COCO uses 120 validation images. ImageNet uses the final 150 Clean300 images. Both are 256 × 256. Kodak uses all 24 center crops at 256 × 256 for 4B and 512 × 512 for 5B.
- Each condition has one paired draw per image. Methods share channel and noise draws. The 2,000-resample percentile bootstrap draws paired images within dataset, preserving each image's repeated channel and SNR observations for aggregate comparisons. Macro estimates give each dataset equal weight. Intervals are conditional on the fitted models, transform seed and draws. They exclude retraining variability and have no multiplicity correction.
- The [independent verifier](../experiments/verify_wave3.py) resampled the saved scores by direct indexing. It caught a first-pass summary bug that reused DDIM labels for the longer Wiener metric list. After rebuilding with separate schemas, all 108 rows and 12 aggregate tables in 4B and all 54 rows and eight aggregate tables in 5B passed. The maximum absolute discrepancy across reported means and interval endpoints was **2.08 × 10⁻¹⁴**. This checks the statistics conditional on recorded image scores.
- Cross-run replication is a separate check. The old 4B scores matched Wave 2 exactly. For raw and natural 5B methods on the 12 overlapping Wave 2 settings, the maximum change in a cell mean was 0.000156 across all four image metrics. The implementation uses FP16 model inference, different arithmetic grouping and larger 256-pixel batches.
- The [Wave 3 tests](../tests/test_wave3.py) passed for capacity weights, MMSE optimality conditions, orthogonal transforms and power accounting. Runs were offline on physical GPU 2. Peak PyTorch reservation was 0.864 GB for 4B and 9.601 GB for 5B. Figure 5 uses the verified aggregate tables.
