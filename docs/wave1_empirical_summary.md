# Wave 1 empirical results

## ShellCSI

**0 of 99 noisy cells passed.** Shell fusion estimated channel power more accurately than the highest-PSNR global receiver in every cell. That advantage did not carry through to PSNR. The screen required at least 0.30 dB over the best global receiver, a positive paired 95% interval for the gain, and improved power and amplitude NMSE.

| Representation | L | Cells | Mean PSNR gain over best global (dB) | Best gain (dB) | Mean gain from fusion alone (dB) |
|---|---:|---:|---:|---:|---:|
| Frozen VAE | 8 | 18 | −2.639 | −0.697 | −0.138 |
| Frozen VAE | 16 | 18 | −2.336 | −0.791 | −0.065 |
| Frozen VAE | 32 | 18 | −1.895 | −0.568 | +0.003 |
| Frozen VAE | 64 | 18 | −1.524 | −0.361 | +0.048 |
| ConvNeXt | 32 | 27 | −0.459 | −0.057 | +0.034 |

**Clean recovery.** On ImageNet test150 at L=32, projecting frozen codes reduced noiseless PSNR from 23.610 to 20.684 dB. Within the learned architecture, the global, post-hoc projected and shell-trained models reached 24.852, 24.681 and 24.762 dB. The training gain over projection was 0.081 dB [0.041, 0.123]. Its intervals included zero on Kodak and COCO. The learned global model already tolerated projection relatively well. These results give limited evidence for angular compensation.

**Why the pilot matters.** At 20 dB SNR and −5 dB CSI NMSE on ImageNet, learned ShellCSI achieved power NMSE 0.000314 and 22.369 dB PSNR. An extra pilot achieved 0.009573 and 24.216 dB. The paired PSNR difference was −1.848 dB [−1.986, −1.722]. Energy fusion retained the original pilot phase. The extra pilot updated both phase and magnitude and won all 33 cells at −5 dB CSI NMSE. This is consistent with a phase limitation, without isolating phase as the sole cause.

## CommonFade

**0 of 240 distinct settings passed** the 3% LPIPS improvement screen against the strongest baseline with a paired interval excluding zero. The JSON has all 288 requested rows. At perfect CSI, changing ρ has no effect, so 48 repeated rows are counted only once per underlying setting.

| Codec | Differential MSE vs standard interleaving | Sobel RMSE vs standard | PSNR vs standard | LPIPS vs covariance-aware interleaving |
|---|---:|---:|---:|---:|
| Frozen VAE | −23.77% | −5.99% | −0.303 dB | +12.19% |
| Learned global | −24.35% | +0.33% | −0.587 dB | +4.41% |

Positive LPIPS changes indicate worse quality. Standard interleaving alone would have yielded 19 apparent frozen wins. Covariance-aware interleaving had the lowest LPIPS among the four baselines in all distinct cells. Giving both routes the covariance-aware receiver still left grouping 10.24% worse on frozen and 5.19% worse on learned codes.

**The sign prediction held before equalization.** At −5 dB CSI NMSE and ρ=0, frozen ImageNet differential-error savings were +0.316 for positive pairs and −0.315 after flipping, close to the predicted ±0.314. At ρ=1 both vanished. Undoing the sign change with paired sign-adjusted noise gave exactly identical decoder inputs. This control cannot establish a sign reversal in decoded image quality. With perfect CSI, grouping still reduced differential MSE by 9.41% on frozen codes and 9.95% on learned codes, so that gain alone does not identify a CSI-error effect.

**Decision.** Retain the channel estimation and differential-error results as mechanism checks. Neither method earned advancement as an image-quality improvement under the declared thresholds.

## How to interpret the results

- The COCO training split provided 4,000 images for fitting and a disjoint 256 for calibration. The codecs shared initialization, random draws and pilot-only training for 2,000 steps each, batch 32, 128² crops, 4–20 dB SNR and −25 to −5 dB CSI NMSE. Evaluation used the last 150 ImageNet images, all 24 Kodak crops and, except for frozen ShellCSI, 120 COCO validation images. Inputs were 256² except for frozen CommonFade on 512² Kodak crops.
- The frozen VAE sent 1/32 complex symbols per pixel with a COCO-calibrated decoding scale. The learned stride nominally gives 1/12. Right padding gives 5,632 symbols at 256², or 0.08594 per pixel. Compare methods within each codec.
- ShellCSI used numerical posterior moments from a Rician conditional prior and noncentral chi-square energy likelihood. Global payload fusion integrated a fitted lognormal block-energy prior. Both used a 0.005 RMS grid up to 5, with boundary clipping, followed by a linear equalizer using those moments. Power NMSE uses the Rayleigh population denominator E[|h|⁴] = 2. The amplitude statistic uses the magnitude of the posterior complex mean. One extra unit pilot replaced one cycling payload slot per block with equal total uses and energy. All schemes had the same starting CSI.
- CommonFade used 16-symbol spatial groups calibrated offline. The interleaver placed each group's symbols on 16 distinct blocks. The covariance-aware receivers used the fitted complex covariance and the error covariance. Varying ρ preserves per-block fading and NMSE but also changes cross-block channel correlation. The raw error identity need not hold after channel equalization.
- Tables average cells equally. JSON intervals use 2,000 paired image bootstrap draws (seed 42), proposed minus comparator. They are pointwise, with one training seed and one channel realization per image per cell. CommonFade reuses base draws across conditions. No correction for multiple comparisons or best-baseline selection was applied.

Run [the offline driver](../experiments/run_wave1.sh) on GPU 2. The scripts resume existing JSON rows. Use fresh output paths for independent replications. [ShellCSI results](../results/exp1_shell_csi.json) and [CommonFade results](../results/exp2_common_fade.json) include all cell means and paired intervals.
