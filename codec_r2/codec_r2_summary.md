# S²-PLH R2 codec and synchronization audit

**Canonical synchronization passed all four hardware pairs. The requested substantial current-frame improvement remains unmet.** The 3,360 canonical full-stream attempts and 560 alternating-drop attempts reproduced every authoritative state. On the 2,400 wire comparisons, current quality changed by −0.0004 dB and next-frame quality by +0.0111 dB. The CPU reference path exceeded the 33.3 ms frame budget for 30 fps even on full P decode.

## What the package guarantees

For identical inputs, parent state, wire options and arithmetic profile, `use_lca` cannot affect the encoded symbols or full reconstruction. The learned paths run only for missing stages. A partial reconstruction becomes a different parent, so **subsequent** encodes can legitimately change in size and content. The tests compare full packets directly against the unmodified R1 codec in native strict CUDA mode with both headers set to zero tag bits. They separately compare canonical LCA on/off bytes and both reference tensors. CRC framing changes R1's tagged header. Switching arithmetic profiles can also change symbols and reconstructions. There is no claim that a canonical stream equals a native R1 stream.

The default profile uses a shared Xeon FP32 implementation with channels-last CPU weights, archived CUDA-derived DCVC-RT CDFs, Q4.12 references and a 16-bit CRC. The encoder and hyper-encoder run on the selected endpoint. Context, priors, symbol indexing and the authoritative synthesis path, including partial completion, use CPU FP32 at both ends. This also works with a CPU-only receiver. Optional GPU synthesis via `native_display=True` writes `last_display` without feeding local rounding errors into the reference ring. `display(ref)` always uses the authoritative state. This design costs CPU time and GPU display mode duplicates synthesis. The audit covers one machine with a common CPU runtime. It does not establish portability across different CPU libraries, instruction sets or thread configurations.

## Completion and training

The adapter has **1,814,368 trainable parameters**. The P latent, P feature and I latent heads have 589,728, 320,256 and 904,384 parameters, respectively. They use 4/3/4 residual blocks with alternating 3×3 and 5×5 depthwise kernels, pointwise mixing, SiLU, and per-block FiLM from QP/63. An inverse hyperbolic sine compresses input range. Zero output projections start at BaseMAP. Later I priors recurse on the observed prefix and imputed means. The residual is masked to missing coefficients. The feature head operates before frozen synthesis.

The loaders access only 40 fit and 20 calibration clips. The DAVIS manifest has 90 unique names and 1,260 unique frame paths including the 30 unused test clips. Only fit images enter either optimization phase. The 18-minute recurrent phase sampled 128×128 crops from scales 1, 0.75 and 0.5 with rotations and flips. Each batch contained eight six-frame sequences, one all-base, two with one drop followed by full P frames and five with independent 50% drops. Sampling cycles through every fit clip and QP. AdamW and a cosine schedule trained the adapter with TF32 enabled, using RGB plus YCbCr squared error, a 0.2 full-teacher term and 0.02 feature alignment. Each next analysis uses the impaired checkpoint. Gradients traverse the recurrent receiver with straight-through Q4.12 and discrete symbols held fixed. Teachers are local full reconstructions from that same parent. Training omits byte coding.

The second phase uses 330 seconds of paired I and P refinement on the same fit set. It optimizes per-example log losses to balance easy and difficult frames. The latent corrections are multiplied by the clipped predicted scale factor `clamp(2s, 0.05, 2)`. This phase addresses the weak current-frame results seen in an intermediate calibration check. Calibration is therefore development data. No generalization claim on test clips follows from this package.

The joint phase finished 13,167 updates and the refinement 9,084. The refined feature head alone cost 0.1865 dB on the following full P frame in the 64-QP development sweep. To protect continuation quality, I scored nine feature settings on 40 fit clips using eight QPs per clip, rotating through all 64. The objective maximizes the smaller of the mean current and next gains. The sole option positive on both fit metrics used the recurrent phase’s feature projection multiplied by −0.25, folded into its last layer. Both latent heads come from refinement. See `head_strict_r2.json`. The final checkpoint is `checkpoints/lca_r2.pt`. The other two checkpoints preserve the intermediate weights.

## Quality and rate

Both wire tables contain 2,400 rows with identical packet lengths, full errors and hold costs. They use 20 calibration clips, all four scales, QPs 0/12/24/36/48/63, I cuts at frame zero and P samples at frames 1 and 5. Each next frame is re-encoded at the same QP against its own parent. The next-frame comparison does not constrain the new packet length. The wire measurements use strict CUDA analysis and the canonical profile.

The tables retain the R1 keys `base_map_mse` and `next_base_map_mse` in both files. They represent the selected completion method. Use `source_cal_r2.json` for LCA and `source_cal_basemap_r2.json` for the control. `quality_r2.json` gives the breakdown by scale and QP.

Gain is LCA minus BaseMAP PSNR from rounded RGB8 pictures. L and A are mean natural logs of base/full and hold/full MSE ratios. L/A divides the two means. G_B averages the positive part of the log next-base/next-full MSE ratio. Arrows run from BaseMAP to LCA. The 95% intervals resample whole clips.

| Sample | Base bytes | Full dB | Base dB | Gain dB [95% interval] | L | L/A | Next gain dB | G_B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 612.0 | 25.401 | 22.921 → 22.920 | -0.0004 [-0.0031, +0.0019] | 0.5712 → 0.5713 | 0.2253 → 0.2253 | +0.0111 | 0.0873 → 0.0850 |
| P | 254.1 | 24.665 | 23.650 → 23.647 | -0.0034 [-0.0072, +0.0000] | 0.2336 → 0.2344 | 0.1604 → 0.1610 | +0.0154 | 0.0258 → 0.0229 |
| I1 | 504.2 | 25.893 | 20.533 → 20.547 | +0.0144 [+0.0096, +0.0191] | 1.2341 → 1.2308 | 0.3791 → 0.3781 | +0.0192 | 0.2038 → 0.1994 |
| I2 | 862.6 | 25.893 | 22.510 → 22.506 | -0.0044 [-0.0081, -0.0010] | 0.7789 → 0.7799 | 0.2393 → 0.2396 | +0.0051 | 0.1219 → 0.1207 |
| I3 | 1184.8 | 25.893 | 24.260 → 24.255 | -0.0053 [-0.0078, -0.0029] | 0.3759 → 0.3772 | 0.1155 → 0.1159 | +0.0006 | 0.0593 → 0.0591 |
| P 1× | 535.5 | 28.172 | 26.272 → 26.269 | -0.0029 [-0.0079, +0.0020] | 0.4374 → 0.4381 | 0.1871 → 0.1874 | +0.0174 | 0.0334 → 0.0301 |
| I1 1× | 1050.5 | 30.787 | 22.836 → 22.863 | +0.0271 [+0.0211, +0.0331] | 1.8308 → 1.8246 | 0.4178 → 0.4164 | +0.0296 | 0.2645 → 0.2577 |
| I2 1× | 1806.2 | 30.787 | 25.322 → 25.326 | +0.0050 [-0.0006, +0.0102] | 1.2585 → 1.2574 | 0.2872 → 0.2869 | +0.0121 | 0.1610 → 0.1582 |
| I3 1× | 2487.3 | 30.787 | 27.795 → 27.789 | -0.0065 [-0.0121, -0.0001] | 0.6889 → 0.6904 | 0.1572 → 0.1575 | +0.0012 | 0.0810 → 0.0808 |

The separate 64-QP sweep uses batched, full-resolution strict CUDA inference, no rANS, I at frame 0 and P at frame 1 after a full I. This covers all 20 clips, 5,120 comparisons and their continuations. The array index in `validation_r2.json` is the QP.

| Cut | Mean gain dB | Min to max QP gain dB | Positive QPs | Mean next gain dB | QPs with smaller G_B |
|---|---:|---:|---:|---:|---:|
| P | +0.0004 | -0.0049 to +0.0071 | 34/64 | +0.0229 | 60/64 |
| I1 | +0.0288 | -0.0030 to +0.0621 | 57/64 | +0.0304 | 60/64 |
| I2 | +0.0042 | -0.0181 to +0.0264 | 39/64 | +0.0107 | 51/64 |
| I3 | -0.0057 | -0.0282 to +0.0069 | 29/64 | +0.0018 | 34/64 |

The largest consistent benefit was at the shortest intra prefix. P-frame continuation also improved, with G_B lower in 60 of 64 QP groups. Current P-frame quality was essentially flat and I3 regressed on average. The all-row confidence interval includes zero. For applications prioritizing current quality or latency, the measurements favor retaining BaseMAP as a control. The all-row average counts two P samples and one sample per I cut at each operating point. It is not a prediction for a particular network loss process.

## Hardware results

The real full-stream replay contains 20 clips × 14 frames × 3 QPs (16, 32, 48) per pair and profile. The two A800 precision endpoints use distinct network instances on physical GPU 1, toggling cuDNN and matmul TF32 with synchronization. TF32 TX packets are multicast to both listeners. Both controls use the native priors, native tables and no digest. The boundary control checkpoints only the reference. TX runs through each GOP. On failure RX holds its last valid picture and state, or starts from gray if the IDR failed. A failed IDR can therefore affect the other 13 frames. The counts measure free-running sessions, not independent packet error probabilities.

Each row covers 840 attempts. Invalid counts are checked rANS terminal-state or cursor failures. Silent counts are successful decodes with unequal frame or feature tensors. Loss is mean signed RGB8 TX PSNR minus local displayed PSNR in dB, including holds. Timings are synchronized wall means in ms per frame, collected during concurrent work. Per-frame records and per-QP statistics are in `cross_hardware_r2.json`.

| Profile | TX → RX | Invalid | Silent | Loss dB | TX ms | RX ms |
|---|---|---:|---:|---:|---:|---:|
| Canonical | A800 TF32 → Xeon | 0 | 0 | 0.0000 | 58.58 | 45.53 |
| Canonical | A800 TF32 → A800 FP32 | 0 | 0 | -0.0001 | 58.58 | 54.93 |
| Canonical | A800 FP32 → Xeon | 0 | 0 | 0.0000 | 51.59 | 40.25 |
| Canonical | Xeon → A800 TF32 | 0 | 0 | -0.0001 | 47.37 | 47.23 |
| Native | A800 TF32 → Xeon | 840 | 0 | 16.3856 | 13.44 | 23.96 |
| Native | A800 TF32 → A800 FP32 | 840 | 0 | 16.3856 | 13.44 | 10.96 |
| Native | A800 FP32 → Xeon | 534 | 306 | 9.9852 | 18.33 | 32.57 |
| Native | Xeon → A800 TF32 | 840 | 0 | 16.3784 | 48.28 | 9.39 |
| Q4.12 only | A800 TF32 → Xeon | 840 | 0 | 16.3826 | 13.43 | 24.18 |
| Q4.12 only | A800 TF32 → A800 FP32 | 840 | 0 | 16.3826 | 13.43 | 11.17 |
| Q4.12 only | A800 FP32 → Xeon | 783 | 57 | 13.7059 | 18.61 | 28.28 |
| Q4.12 only | Xeon → A800 TF32 | 840 | 0 | 16.3813 | 45.10 | 9.21 |

Every control GOP first failed at frame zero when silent mismatches count as failures. All 240 canonical GOPs completed with identical reference states and zero guard rejections. The optional local GPU display can differ slightly from the canonical picture.

The alternating-drop replay in `partial_r2.json` also matched 560/560 reference states in the two Xeon ↔ A800 TF32 directions. It covers 280 partial frames, cycling I cuts 1–3 by clip, plus the subsequent full P frames at QP 32.

### Isolated latency

Mean wall ms per 256×256 frame at QP 32, batch one, 16 OpenMP threads. Each measurement uses four warmups and 30 synchronized samples. Prior time includes context, hyper synthesis, masked quantization and index generation. It excludes y/z transfer, analysis, rANS and final reconstruction. Full encode and decode are end to end with a cached parent tag. The partial timings are for cut 1.

| Frame | Arithmetic | Prior | Encode | Full RX | BaseMAP RX | LCA RX |
|---|---|---:|---:|---:|---:|---:|
| I | native_fp32 | 7.668 | 17.699 | 14.153 | 13.447 | 13.609 |
| I | cpu_nchw | 45.723 | 130.500 | 126.385 | — | — |
| I | cpu_channels_last | 36.961 | 111.609 | 94.216 | 96.333 | 99.646 |
| P | native_fp32 | 4.468 | 8.903 | 7.748 | 7.133 | 8.716 |
| P | cpu_nchw | 40.643 | 80.510 | 90.664 | — | — |
| P | cpu_channels_last | 39.707 | 62.391 | 54.364 | 69.744 | 78.869 |

Computing the CRC on a fresh GPU P parent took 3.597 ms including quantization and host transfer. The two CPU layouts were checked for round trips on the timing examples. Only channels-last underwent the complete cross-hardware replay. See `timing_r2.json` for medians, p95 and individual stage index differences.

On the I probe, TF32 changed 854 index positions versus CPU with common y, z and reference. Using identical decoded latents and context but native GPU FP32 synthesis instead of CPU changed 21 picture and 0 feature values even after Q4.12 rounding.
On the P probe, TF32 changed 113 index positions versus CPU with common y, z and reference. Using identical decoded latents and context but native GPU FP32 synthesis instead of CPU changed 41 picture and 79 feature values even after Q4.12 rounding.

## Reference protocol

Byte zero carries IDR, part, padding, cut, scale and parent sequence. Byte one holds QP and two salt bits in 8/16-bit profiles. For the 4-bit profile the low two bits of byte one are zero, and byte two carries the nibble shifted left three with salt in its low two bits. Widths are 2/3/3/4 bytes for tags of 0/4/8/16 bits. CRC-16/CCITT-FALSE uses polynomial 0x1021, initial value 0xffff, no reflection or final XOR, and check value 0x29b1. For frame then optional feature, feed four big-endian uint32 dimensions followed by contiguous little-endian signed Q4.12 int16 data in logical NCHW order. Append the two-bit salt as one byte. Retain low tag bits and transmit in big-endian order. Salt does not repair a CRC collision. CRC provides no authentication.

An accepted inter saves its selected parent in the previous slot and toggles the sequence bit. IDR clears the old RX parent. The two populated RX slots thus always have opposite sequence bits. With collision-free tags and identical state updates, an accepted inter has the intended parent. `protocol_proof_r2.json` enumerates 78 abstract states and 1,248 transitions and records zero unsafe accepts over 100,000 seeded transitions. The abstraction preserves equality and sequence and assumes distinct fresh children. The randomized test hashes synthetic state IDs, separately from the real codec witnesses.

In five real zero-bit trials, correct detail-loss feedback yielded five exact children. False detail ACKs and previous-slot rollbacks each yielded five invalid terminations. With 16 bits the former caused five guards and the latter five exact recoveries. The zero-bit selector tries the active slot even when the parent sequence differs. A detail erasure alone does not imply desynchronization.

Under a clean suffix after divergence, 19,506 sampled states recovered by inter prediction. Another 980, 227 and 231 needed one, two and three failed probes before scheduling IDR, respectively. Three consecutive observed NACKs force the *next* slot to intra. Ongoing feedback errors or IDR losses can delay actual recovery indefinitely. The observed 6,451 wrong same-sequence probes per 100,000 slots imply 0.1063 expected collisions per hour at 30 fps under a uniform 16-bit syndrome model. Under independent trials this is about 10.09% probability of at least one collision. This is a model conditional on the simulated error rates, not a measured hourly probability of silent drift. Retried CRC collisions can be correlated.

## Use and reproduce

Run inside `codec_r2` in the supplied workspace. Source `env.sh` in Bash. Supply normalized NCHW YCbCr on the endpoint device. Keep references immutable because the CRC prefix is cached. Negotiate geometry, tag width, fixed-point mode, canonical mode and completion weights before a session.

```python
from s2_plh_codec_r2 import S2PLHCodec
from fbl_r2 import R2Controller

tx = S2PLHCodec(device="cuda", use_lca=True)
rx = S2PLHCodec(device="cpu", use_lca=True)
policy = R2Controller(use_lca=True)
packets, full = tx.encode(x, None, q=32, split=1)
base = rx.decode(packets[0], None, None)
```

Set `use_lca=False` at both endpoints and in the controller to use BaseMAP. Keep canonical mode enabled for heterogeneous sessions. For native arithmetic use `canonical_prior=False` and set `fixed=False` only for the uncheckpointed control. The frozen DCVC-RT source, compiled checked rANS extension, pretrained checkpoints and DAVIS data remain external read-only dependencies.

```bash
source env.sh
sha256sum -c SHA256SUMS
"$P" test_r2.py
```

To regenerate from scratch use the commands below. The training schedule is wall-clock based, so step counts, weights, measurements and checksums can change. The control calibration caches prefixes under `runtime/` for the paired export.

```bash
source env.sh
"$P" freeze_tables.py
"$P" train_lca.py
"$P" refine_lca.py
"$P" fit_strict.py
"$P" select_head.py
"$P" source_cal.py --control
"$P" source_cal.py
"$P" quality.py
"$P" validate_lca.py
"$P" cross_hardware_audit.py
"$P" partial_audit.py
"$P" protocol_proof.py
"$P" timing.py
"$P" test_r2.py
sha256sum *.py *.sh *.json *.md *.log checkpoints/* > SHA256SUMS
```
