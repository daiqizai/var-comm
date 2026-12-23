# Step 1 V3 validation

CO-4Ring improved both matched receivers over ZC on all ten primary comparisons. On Rapp at 1 dB IBO, switching from ZC to CO-4Ring gained 0.208 dB on Kodak and 0.257 dB on ImageNet with Fast WL-DA. Holding the pilots fixed, V3 and Hua-ICL were close. The largest adverse result was the drop under time-domain Rapp clipping in OFDM.

The [validation JSON](step1_v3_validation.json) contains 356 results, per-draw means, image-level PSNR and LPIPS, paired confidence intervals, gate measurements, analytical bias and variance, checkpoint hashes, training traces and timings. Kodak24 uses five draws (7201–7205), averaged within image. ImageNet-Ext200 uses seed 8201. All primary rows use k=32 and the phase12 10-bit AGC convention. Piloted methods use four pilots per subblock. Official SwinJSCC without equalization uses all 4,096 symbols for payload.

## Primary PSNR in dB

C1 is 10 dB AWGN, C2 is 12 dB Rapp with 1 dB IBO, C3 is 8 dB Middleton Class A, C4 is 10 dB RF I/Q imbalance with phase noise, and C5 is multipath with nominal 13 dB and actual 4 dB. The mean weights all five channels equally. The first four rows share the deterministic QPSK phase sequence, sampling schedule and seed. The earlier cached Hua models use the original phase12 protocol.

### Kodak24

| Receiver | C1 | C2 | C3 | C4 | C5 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| **CO-4Ring + V3** | 28.258 | 26.492 | 27.859 | 27.839 | 25.440 | 27.178 |
| CO-4Ring + Hua-ICL | 28.288 | 26.457 | 27.894 | 27.803 | 25.546 | 27.197 |
| ZC + V3 | 28.173 | 26.284 | 27.788 | 27.773 | 25.387 | 27.081 |
| ZC + Hua-ICL (scrambled) | 28.187 | 26.242 | 27.812 | 27.718 | 25.521 | 27.096 |
| Frozen 4-Ring + Hua-ICL | 28.198 | 26.481 | 27.820 | 27.382 | 25.523 | 27.081 |
| Hua-ICL (ZC) | 28.175 | 26.139 | 27.805 | 27.419 | 25.500 | 27.008 |
| Hua-ICL (Gaussian) | 28.128 | 26.135 | 27.750 | 27.352 | 25.351 | 26.943 |
| V2 Ours-Det | 28.128 | 26.514 | 27.726 | 27.117 | 25.447 | 26.986 |
| Subband-LMMSE | 28.114 | 26.011 | 27.595 | 26.755 | 25.501 | 26.795 |
| V2 closed-form on trained backbone | 28.081 | 26.435 | 27.521 | 27.700 | 25.481 | 27.044 |
| V3 closed-form on trained backbone | 27.923 | 26.402 | 27.364 | 27.548 | 25.463 | 26.940 |
| V3 at initialization | 28.046 | 22.954 | 27.053 | 28.271 | 21.648 | 25.594 |
| DirectRefiner with context | 27.732 | 26.214 | 27.346 | 27.319 | 25.137 | 26.750 |
| DirectRefiner without context | 27.734 | 26.200 | 27.339 | 27.324 | 25.128 | 26.745 |
| Official SwinJSCC | 28.954 | 18.893 | 28.456 | 26.750 | 11.592 | 22.929 |
| Official + LMMSE | 28.046 | 22.276 | 27.072 | 27.237 | 21.844 | 25.295 |
| Official + perfect CSI | 28.181 | 23.411 | 27.292 | 27.985 | 22.373 | 25.848 |
| Tuned LMMSE backbone + perfect CSI | 28.246 | 26.454 | 27.813 | 28.052 | 25.844 | 27.282 |
| ZC + known Rapp gain correction | — | 26.409 | — | — | — | — |
| BPG + NR, pilot CQI | 28.256 | 12.817 | 12.817 | 27.467 | 12.817 | 18.835 |
| BPG + NR, EVM CQI, clipped LLR | 28.051 | 27.047 | 25.881 | 27.380 | 12.817 | 24.235 |
| BPG + NR, post-hoc best MCS | 28.695 | 28.053 | 27.615 | 27.878 | 25.759 | 27.600 |

### ImageNet-Ext200

| Receiver | C1 | C2 | C3 | C4 | C5 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| **CO-4Ring + V3** | 27.426 | 25.540 | 26.944 | 26.919 | 24.303 | 26.226 |
| CO-4Ring + Hua-ICL | 27.464 | 25.466 | 26.998 | 26.920 | 24.396 | 26.249 |
| ZC + V3 | 27.333 | 25.283 | 26.879 | 26.857 | 24.241 | 26.119 |
| ZC + Hua-ICL (scrambled) | 27.349 | 25.207 | 26.895 | 26.816 | 24.366 | 26.127 |
| Frozen 4-Ring + Hua-ICL | 27.374 | 25.467 | 26.951 | 26.403 | 24.379 | 26.115 |
| Hua-ICL (ZC) | 27.335 | 25.086 | 26.917 | 26.435 | 24.340 | 26.023 |
| Hua-ICL (Gaussian) | 27.289 | 25.076 | 26.858 | 26.390 | 24.201 | 25.963 |
| V2 Ours-Det | 27.294 | 25.520 | 26.831 | 26.165 | 24.312 | 26.024 |
| Subband-LMMSE | 27.251 | 24.947 | 26.676 | 25.819 | 24.351 | 25.809 |
| V2 closed-form on trained backbone | 27.247 | 25.445 | 26.639 | 26.855 | 24.373 | 26.112 |
| V3 closed-form on trained backbone | 27.071 | 25.400 | 26.431 | 26.655 | 24.349 | 25.981 |
| V3 at initialization | 27.339 | 21.874 | 26.337 | 27.556 | 19.757 | 24.573 |
| DirectRefiner with context | 27.076 | 25.359 | 26.577 | 26.552 | 24.104 | 25.934 |
| DirectRefiner without context | 27.074 | 25.354 | 26.573 | 26.552 | 24.095 | 25.930 |
| Official SwinJSCC | 28.275 | 17.478 | 27.697 | 25.737 | 11.183 | 22.074 |
| Official + LMMSE | 27.357 | 21.198 | 26.383 | 26.213 | 19.803 | 24.191 |
| Official + perfect CSI | 27.508 | 22.333 | 26.548 | 27.274 | 20.517 | 24.836 |
| Tuned LMMSE backbone + perfect CSI | 27.408 | 25.435 | 26.902 | 27.177 | 24.725 | 26.329 |
| ZC + known Rapp gain correction | — | 25.381 | — | — | — | — |
| BPG + NR, pilot CQI | 26.113 | 13.268 | 16.015 | 25.782 | 11.500 | 18.535 |
| BPG + NR, EVM CQI, clipped LLR | 26.776 | 25.546 | 23.656 | 25.792 | 11.500 | 22.654 |
| BPG + NR, post-hoc best MCS | 27.238 | 26.840 | 26.512 | 26.601 | 22.638 | 25.966 |

The digital comparison uses a separate sounding frame before data transmission. Pilot CQI uses the phase12 LLR limit of 50. EVM CQI uses a known Gaussian reference and a limit of 12. Both use the stale nominal CQI in C5. The noncausal oracle picks the highest-PSNR successfully decoded BPG image over 27 MCS choices with clipped LLRs. Perfect CSI denotes a model-based reference, including Gaussian Bussgang moments on Rapp. It does not guarantee the highest image PSNR.

### Paired PSNR difference against matched CO-4Ring + Hua-ICL

Entries are V3 minus Hua-ICL in dB, with image-level 95% percentile intervals from 5,000 paired bootstrap resamples. These describe image variation with one training seed.

| Channel | Kodak24 | ImageNet-Ext200 |
|---|---:|---:|
| C1 | -0.030 [-0.039, -0.021] | -0.038 [-0.051, -0.025] |
| C2 | +0.036 [-0.002, +0.071] | +0.075 [+0.050, +0.100] |
| C3 | -0.035 [-0.047, -0.023] | -0.053 [-0.075, -0.034] |
| C4 | +0.036 [+0.016, +0.062] | -0.001 [-0.021, +0.018] |
| C5 | -0.105 [-0.138, -0.072] | -0.093 [-0.124, -0.063] |

### C1 gap and DirectRefiner

The Kodak 0.840 dB loss from official SwinJSCC to tuned Subband-LMMSE decomposes along the measured path into −0.773 dB for switching to punctured transmission with perfect-CSI LMMSE, +0.065 dB for tuning the backbone at perfect CSI and −0.132 dB for replacing perfect CSI with pilot estimates. The first term includes equalization and frame-format changes. The controls do not isolate puncturing alone.

Both one-pass refiners use the same frozen Stage-1A model and zero flow-matching loss. Context changes mean PSNR by less than 0.005 dB on both datasets. Lower LPIPS is better.

| Dataset | PSNR with | PSNR without | LPIPS with | LPIPS without |
|---|---:|---:|---:|---:|
| Kodak24 | 26.74972 | 26.74502 | 0.16543 | 0.16557 |
| ImageNet-Ext200 | 25.93360 | 25.92955 | 0.15156 | 0.15134 |

## Waveform and impairment diagnostics

Each cell shows Kodak / ImageNet PSNR in dB. The OFDM test uses 16 frequency bins, a unitary IFFT and FFT for PA distortion, and conjugation at the mirror frequency for I/Q imbalance. Saleh uses the specified AM/AM and AM/PM laws with input drive scaled by backoff.

| Condition | V2 WL-DA | V3 WL-DA | LMMSE | CO-4Ring Hua | CO-4Ring V3 | V2 Det |
|---|---:|---:|---:|---:|---:|---:|
| IRR12 | 27.70 / 26.86 | 27.55 / 26.66 | 26.76 / 25.82 | 27.81 / 26.92 | 27.84 / 26.92 | 27.12 / 26.17 |
| IRR16 | 27.75 / 26.91 | 27.54 / 26.65 | 27.39 / 26.47 | 28.01 / 27.14 | 28.04 / 27.16 | 27.59 / 26.67 |
| IRR20 | 27.72 / 26.91 | 27.34 / 26.44 | 27.70 / 26.79 | 28.08 / 27.23 | 28.09 / 27.23 | 27.81 / 26.91 |
| IRR24 | 27.82 / 26.98 | 27.26 / 26.32 | 27.84 / 26.94 | 28.11 / 27.26 | 28.07 / 27.20 | 27.89 / 27.00 |
| IRR28 | 27.86 / 27.00 | 27.76 / 26.88 | 27.91 / 27.00 | 28.12 / 27.27 | 28.09 / 27.22 | 27.92 / 27.04 |
| IRR32 | 27.88 / 27.03 | 27.81 / 26.94 | 27.93 / 27.03 | 28.13 / 27.27 | 28.07 / 27.21 | 27.94 / 27.06 |
| Saleh1 | 25.65 / 24.69 | 25.50 / 24.59 | 25.53 / 24.55 | 25.35 / 24.45 | 25.51 / 24.62 | 25.67 / 24.72 |
| Saleh3 | 26.23 / 25.30 | 26.11 / 25.21 | 26.10 / 25.15 | 26.05 / 25.17 | 26.06 / 25.20 | 26.24 / 25.31 |
| OFDM_Rapp | 22.34 / 21.56 | 22.01 / 21.14 | 24.20 / 23.42 | 25.20 / 24.23 | 19.01 / 17.68 | 24.09 / 23.18 |
| OFDM_IQ | 27.16 / 26.23 | 27.53 / 26.59 | 27.16 / 26.17 | 27.68 / 26.78 | 27.57 / 26.63 | 27.24 / 26.25 |

## Pilot and gate checks

The projected pilot powers are 0.171933, 0.605169, 1.262899 and 1.960000. The maximum normalized Gram cross term was 9.42×10⁻⁸. The bank uses zero trainable pilot floats. At Rapp IBO 1 dB, the absolute gain bias was 0.1951 for ZC, 0.0493 for CO-2Ring and 0.0597 for CO-4Ring. The JSON reports both local and frame-normalized Gaussian pilot moments.

The QPSK sequence preserved every tested payload magnitude and inverted exactly. V3 mean half-wideband circularity fell from 0.03621 to 0.01168 on Kodak and from 0.03275 to 0.01182 on ImageNet. Both exceed the 0.010 target. This magnitude check applies before any IFFT.

The 99.5th percentile of the clipped clean validation statistic on val_500 gave thresholds 0.02483 and 0.04966. Gate saturation was zero on C1, C2, C3 and C5 and 100% on C4 on both datasets.

| IRR in dB | Kodak mean gate | ImageNet mean gate |
|---|---:|---:|
| 12 | 1.000 | 1.000 |
| 16 | 1.000 | 1.000 |
| 20 | 1.000 | 1.000 |
| 24 | 0.832 | 0.848 |
| 28 | 0.261 | 0.271 |
| 32 | 0.037 | 0.044 |

## Synchronized GPU 1 latency

Each cell gives equalizer / full RX median milliseconds across 40 repetitions after warmup. Each mode measures all four receivers in one process with rotating order. The 252, 508 and 1,020 symbol cases decode 256×256, 256×512 and 512×512 pixels. Full RX therefore also includes decoder scaling. CUDA Graph replay uses fixed device buffers and excludes graph construction. It matched the eager outputs exactly. Large graph tail spikes, particularly at 1,020 symbols, limit scaling conclusions. The JSON includes p90 measurements.

### Eager

| Receiver | 252 | 508 | 1020 |
|---|---:|---:|---:|
| Subband-LMMSE | 0.509 / 10.107 | 0.514 / 12.900 | 0.510 / 20.506 |
| V2 Ours-Det | 5.551 / 15.521 | 5.622 / 18.289 | 5.567 / 26.005 |
| CO-4Ring + Hua-ICL | 1.939 / 11.468 | 2.680 / 14.217 | 5.149 / 23.797 |
| **CO-4Ring + V3** | 3.666 / 13.421 | 3.719 / 16.156 | 3.684 / 23.790 |

### CUDA Graph replay

| Receiver | 252 | 508 | 1020 |
|---|---:|---:|---:|
| Subband-LMMSE | 0.090 / 5.793 | 0.086 / 9.756 | 0.087 / 18.199 |
| V2 Ours-Det | 1.147 / 6.926 | 1.210 / 10.935 | 1.382 / 19.681 |
| CO-4Ring + Hua-ICL | 0.989 / 6.695 | 1.875 / 11.476 | 4.369 / 60.922 |
| **CO-4Ring + V3** | 0.705 / 6.404 | 0.737 / 10.336 | 0.786 / 18.856 |

V3 cleared 19 ms in eager mode at 252 symbols. Hua-ICL was faster in eager mode. V3 led in graph replay at this size. The measured speedup depends on execution mode. Attention in V3 operates on the fixed probes, while Hua-ICL also attends across the payload. The timings do not demonstrate a quadratic wall-time law.

## Reproduction

Run from the Track A experiment directory with the frozen visual environment and assets available. The main runner validates and reuses complete checkpoint files. The second command supplements the completed result with matched graph replay.

```bash
export CUDA_VISIBLE_DEVICES=1
python scripts/run_step1_v3_validation.py
python scripts/run_step1_cuda_graphs.py
```
