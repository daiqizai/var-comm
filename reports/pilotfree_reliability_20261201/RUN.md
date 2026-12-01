# Single-user reliability experiment

The image encoder and receiver are the frozen SwinJSCC-based V3 `blind_blackbox` pair. Each 256 × 256 RGB image occupies 12,288 complex symbols, grouped in 32 blocks of 384. Each block experiences a constant complex Rayleigh gain, with correlation 0.85 between consecutive blocks. The transmitted frame has unit average power. The 4 and 10 dB conditions refer to the transmit power divided by the variance of complex AWGN.

The primary contrast uses exactly the same image, complex fade, noise, transmitted waveform and frozen V3 model. The `blind` front end sees the received I/Q and a population template computed once from 1,000 training sources. It computes a complex correlation with this template to estimate the phase and amplitude of each block. The `oracle` front end also sees the 32 values of `|h_b|²/N0`. These values use nominal transmit power and convey no phase. Both front ends have the same architecture, initialization, batch sequence and training budget. The two fitted heads have separate learned weights.

## Receiver arms

| Event name | Receiver input or intervention |
| --- | --- |
| frozen_blind | Original learned blind receiver applied directly to the received waveform |
| blind | Trained one-tap front end using three adjacent blocks' observation features and the fixed population template |
| oracle | Matched front end with true channel SNR supplied at each block |
| estimated | Matched front end with SNR computed from the observed waveform by a training-only supervised regressor |
| shifted | Same frozen oracle head, with the SNR vector rotated 16 positions within the frame |
| frame_mean | Same frozen oracle head, with the frame's average linear SNR repeated at all positions |
| pilot4 | Replaces 4 payload coordinates in **each** block with fixed real pilots. Recovers the complex channel from these pilots, estimates noise from pilot residuals and applies the trained front end. Replaced data coordinates are filled with the training population mean. |

The explicit pilot arm uses the same 12,288-symbol and energy budgets. Pilot symbols occupy 128 positions. With pilot power 8 selected on validation data, they consume 1,024 of 12,288 energy units (8.33%). The transmitter rescales the remaining data to satisfy the energy constraint. This source-dependent scale is private to the transmitter. The original-payload waveform allocates zero fixed pilot slots. Its coordinate-wise population mean is measured by the cross-inner-product of mean waveforms on disjoint halves of the training set in `result/implicit_mean.json`.

## Reproduction

The parent study stores the frozen source snapshot and data access functions under `var_comm_inband_image_frontiers_20261128` on the shared PFS. The worker verifies the snapshot, backbone and original blind weights by SHA-256. The execution receipt records the hashes of this experiment's Python files and protocol. The original weight and data paths and the per-file verification procedure appear in `run_probe.py`. The source image IDs and CHW uint8 pixel hashes appear in `result/train1000.json`, `result/val256.json` and `result/common500.json`.

The registration, independent validation selection and test path are defined in `protocol.json`, `receiver.py`, `run_probe.py` and `launch_probe.py`. From a fresh deployment directory at the PFS destinations defined in `transport_probe.py`, the execution sequence is:

```text
python transport_probe.py upload
python transport_probe.py start 3
python transport_probe.py status
python transport_probe.py get
```

The worker selects the latent-stage or pixel-stage checkpoint for each fitted front end on the first 64 validation images at both SNRs. It additionally selects the pilot power from 1, 4 and 8 on those same validation images. All choices are frozen before loading the common500 test split. The formal run scores the same 500 images, two independent channel realizations at both SNRs, for all seven receivers. Each event row identifies its repetition and image, and `result/frames.csv` identifies its channel seed and within-batch index. Published examples use the first three registered test images at repetition zero. The PNGs are display copies of those native floating-point outputs.

For the block-SNR diagnostic, `python state_accuracy.py result` reads the exact `block_states.npz` referenced by checksum in `result/blocks_manifest.json` and writes `result/state_accuracy.csv`. The optional `--arrays` argument accepts an identical copy of the archive. Absolute SNR errors use dB. Within-frame correlations are calculated independently over the 32 block positions of each image and repetition. Outage uses a fixed received SNR threshold of 0 dB. These statistics describe the SISO fading and source distribution in this experiment.
