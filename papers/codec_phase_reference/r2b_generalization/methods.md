## Experimental design and reproducibility

### Which generalization claim was tested?

For each codec, rate, SNR and packing, the rule can see labelled **calibration** transmissions from ImageNet. It has no access to the blind test images or their phases at decision time. This is a transfer test from calibration images to held-out images with one rule across codecs. It does require probing the new codec. No supervised classifier was fitted, and there was no tuning of thresholds after seeing outcomes.

The [locked manifest](predictions.json) contains 32 distinct probe conditions for 35 evaluation cells. It reuses the same probes where the signal model is identical, including the two names for the one-block layout. Its SHA-256 is `02150cf1a102e1cb2d4f4b494673bc1ea830a1573ea0daa128ced4254d8204bb`. Each test record references that hash. A local snapshot separates the two stages. It does not constitute an externally timestamped registration.

| Item | Specification |
|---|---|
| Training | First 4,000 COCO train2017 examples after the common seed-42 permutation, center square resized to 256². Both new networks and the VAE channel statistics use precisely this pool. Swin and SD1.5 retain their original pretraining. |
| Calibration | ImageNet dev150, first half of the shared 300-image file, with one independent channel realization per SNR. |
| Test | The shared COCO blind loader, seed 42 offset 1,000, 150 validation images, followed by 24 Kodak 256² center crops. B3 takes the first 76 of those COCO images and all 24 Kodak images. |
| Scope of “unseen” | All three RGB pools are mutually disjoint by exact pixel hashes. Kodak was present in prior Track 5 diagnostics. It is held out of this calibration and training, with fresh channels. COCO supplies the new evaluation slice. There is no claim of disjointness from the original external pretraining corpora. |
| Simulation | One realization per image and SNR. Uniform independent phases in [0,2π), known unit gain, circular AWGN of power 1/ρ per complex symbol with ρ = 10^(dB/10). Adjacent real channels form I/Q. |
| Paired comparisons | Phase, noise and pilot generators use distinct seeds. For test channels the base is 840000 + 100(dB + 3), followed by offsets 0, 1 and 2. Calibration uses 420000 instead. Matched dimensions share the actual draws. Differing dimensions use prefixes of common random tensors. B3 retains the test indices for payload and phases. |
| Normalization | A single positive scale per image, s = √(2 mean(z²)) for the pre-power-normalization real tensor. The transmitter sends z/s. Average complex power is one per frame, with natural block-to-block variation. The receiver knows s and nominal SNR. No gain, phase or sign metadata are supplied. |

### Codec construction

* **Swin** uses the official DIV2K SA+RA AWGN weights, nested channel IDs, zero fill and the frozen encoder and decoder. Activation precision is FP16, including transmission, with FP32 power, score and angle arithmetic. Network conditioning follows the common helper, flooring the SNR at 1 dB and the rate condition at 32. Physical noise still follows the requested dB. The 8- and 16-channel settings truncate the nested sequence below the training rate range. This is a rate sweep of one checkpoint.
* **Standard and odd CNNs** have identical geometry and 3,442,960 trainable parameters each. Each side has six width-160 ConvNeXt residual blocks with depthwise 5×5 kernels and fourfold pointwise expansion. A 4× pixel unshuffle and two stride-2 convolutions lead to the 16² full-image output grid, with transposed convolutions and pixel shuffle for synthesis. The standard network uses biases, LayerNorm, GELU, affine SNR modulation, RGB in [0,1] and sigmoid output. The odd network uses bias-free signal convolutions, learned channel gains in place of biases, RMSNorm with multiplicative gains only, tanh, and two multiplicative factors of the form 1 + tanh(MLP(SNR)). Only conditioning depends on SNR. Its input is 2x − 1. The cycle stays in centered coordinates with no clipping or RGB round trip. Only display and distortion convert back through (x + 1)/2.
* Both CNNs apply shared weights independently to the four 128² quadrants, then merge before one frame-wide normalization. This deliberate boundary condition makes independent block flips testable. A spatial convolution across quadrant seams would generally preserve only the global sign. The CNNs therefore have different receptive-field boundaries from full-frame Swin and SD1.5. Equal parameter counts do not assert identical function classes.
* Both runs start from seed 9203, reset sampling to 2809, and use identical batch indices, SNRs and AWGN. Training uses 4,000 updates, 64 images with replacement per update, independent uniform 1–13 dB per image, BF16 autocast, FP32 loss, AdamW, weight decay 0.005 and gradient norm cap 1. The learning rate peaks at 0.00045 after warmup and decays by cosine. The objective is RGB MSE + 0.1(1 − SSIM) with non-overlapping 8×8 box statistics per channel and constants 0.01² and 0.03². Training includes the same scale restoration used at inference. Final weights are frozen without test-time parameter updates.
* **SD1.5** uses the local frozen FP16 VAE, deterministic posterior mean, model scaling factor and per-channel centering and standardization fitted on the same 4,000 training images. The decoder undoes all three transformations. Both VAE and Swin clamp decoded RGB to [0,1] before re-encoding. There is no Haar transform, auxiliary denoiser or VAE posterior sample. Each 16² quadrant contains two complex channels, or 512 symbols. The other B1 codecs each use sixteen complex channels over an 8² quadrant, or 1,024 symbols. Packet geometry and channel law match, while rate and pretraining differ.

### Probes, budgets and inference

Let u denote the received real I/Q tensor after true phase removal on calibration data. Write F for the frozen scale-restored decode and re-encode cycle with a fresh output power normalization. For n real coordinates, J(u) = ‖F(u) − u‖²/n. For each block b, flip only that block with T, and let F± = (F(u) ± T F(Tu))/2. The recorded flip gap is

**Δ = J(Tu) − J(u) = −4 ⟨F+ − u, F−⟩ / n.**

The local statistic is C = [J(Rδ u) + J(R−δ u) − 2J(u)] / δ², rotating only b by δ = π/18 radians. **Π** and **κ** are the mean divided by the population SD of Δ and C, respectively, pooled over calibration images and blocks within a condition. A degenerate all-zero gap maps to Π = 0 by convention. Strict positivity excludes ties. Each finite difference uses the same received sample at all angles. The ratios are dimensionless measures of consistency. They are neither calibrated probabilities nor raw second derivatives.

| Calibration | κ below 1 | κ at least 1 |
|---|---|---|
| Π below 1 | Pilot-only, K = 8 | Blind angle followed by K = 2 sign pilots |
| Π at least 1 | Pilot-only, K = 8 | Blind with K = 0 |

The one-SD threshold is a heuristic fixed here because the brief gave no numeric probe cuts. The associated binary predictions are block modulo-π success ≥90% at 10° for high κ, and all-block success ≥97% at 45° when both indices are high. The applied policy also has a 98% frame benchmark. We report point-estimate threshold checks separately from uncertainty.

The blind receiver sees only Y, s, nominal SNR, packing and frozen codec. From all zeros it sweeps an eight-angle grid in raster order, tests the three nonempty π flips of the first pair, then revisits blocks 2, 1, 0. The incumbent is reused, giving 1 + 28 + 3 + 21 = **53** full-frame scores. Antipodal entries are exact negatives and ties preserve the incumbent. The 12 joint Adam steps use β = (0.9, 0.999), ε = 10⁻⁸ and the Track 5 cosine factor from 1 to 0.15 on a base step of 0.135 rad. B3 omits pair flips, so the same forward and reverse traversal costs 1 + 7(2G − 1) scores. Repeating the turning coordinate contributes no new candidates. The gradient passes differentiate the entire cycle, including the observation term. No best-of-truth selection occurs.

Unit pilots are additional, independently noisy uses of the same phase channel. Sign2 chooses the closer of the blind angle and its antipode to the K = 2 sample-mean phase. Pilot2 and Pilot8 estimate angle solely from the pilot mean. All three use the same first two symbols. The latter two baselines avoid cycle search. The payload is never punctured, so comparisons include extra energy and bandwidth. K = 2 adds eight symbols per B1 frame, 0.195% of the CNN/Swin payload. K = 8 adds 32 symbols, 1.56% of the VAE payload.

### Statistical interpretation

For wrapped error e, binary accuracy uses |e| < 90°, severe errors use |e| ≥ 135°, and frame success requires **every** block strictly below the stated threshold. Modulo-π distance is min(|e|, π − |e|). The TV witness is 2 Pr(|e| < 90°) − 1. We preserve small negative sample values near chance. For m = 1, 2, 4 the JSON reports Lₘ = (m mean cos(me))² / mean sin²(me) and Kₘ = Lₘ/(2ρ). These are plug-in information witnesses from the common protocol. K₂ is invariant to π errors and its normalization varies with SNR. A larger K₂ does not imply an equivalent end-to-end pilot saving. A precise mode displaced by 90° can also make the squared numerator large, so the direct modulo success rate is essential.

All uncertainty intervals use 5,000 paired percentile bootstrap draws, seed 543730, sampling source images within dataset and carrying their blocks, methods and SNRs together. They describe source variability under one channel draw per image per SNR. At zero observed errors the percentile interval can collapse. It cannot certify population reliability. No cross-SNR average of K₂ is used. The two datasets are pooled by their actual counts. The JSON retains separate dataset results. Reported PSNR averages image dB values with RGB peak one. All percentages are on the stated samples.
