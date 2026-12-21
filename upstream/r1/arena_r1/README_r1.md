# S2-PLH R1 arena

## Reproduction

Run these commands in `arena_r1`. The scripts use only the assigned frozen Python environment and physical GPU 1. The paths in `env.sh` are specific to this workspace.

```bash
source env.sh
bash build.sh
"$PY" dataset_r1.py
"$PY" phy_r1.py
"$PY" source_rd_audit.py
"$PY" test_arena_r1.py
bash checksum.sh
sha256sum -c SHA256SUMS
```

To check the delivered files without rebuilding, run `source env.sh` and `sha256sum -c SHA256SUMS`. The source stages are also callable as `conv`, `neural`, `score` and `report` in that order. Results are resumable. The per-clip .npy, .json and .metrics files in `$RT/rd` and AWGN trial tables in `$RT/awgn400_*.json` are reused by key. For a cold replication use a fresh cache directory or move these caches aside within the assigned runtime before changing any encoder, channel or metric settings. The tests use the source cache for exact neural replay checks. `WORKERS` controls the CPU source pool and defaults to 36.

The build uses [Fraunhofer VVEnc 1.14.0](https://github.com/fraunhoferhhi/vvenc/releases/tag/v1.14.0), Release with GCC and CMake 3.31.10, plus a local C implementation of LDPC parity and normalized min-sum. PyAV 16.1.0 handles AVC, HEVC and VVC decoding. DCVC-RT uses the official CVPR 2025 image and video checkpoints in `$DCVC/checkpoints` with the read-only neural_core model definitions and rANS extension. The neural source adapter derives from neural_core/core.py and s2_codec.py. Dataset access and LDPC segmentation, rate matching and modulation derive from arena_v2. All generated files, caches and builds reside under the arena or its assigned runtime.

## Data and isolation

| Suite | Sequences | Pixels | Frames | GOP |
|---|---:|---:|---:|---:|
| fit | 35 | 256×256 | 14 | 14 |
| cal | 10 | 256×256 | 14 | 14 |
| davis_test | 20 | 256×256 | 14 | 14 |
| xiph120 | 10 | 256×256 | 120 | 30 |
| hd720 | 12 | 1280×720 | 48 | 24 |

Use `dataset_r1.names(split)` and `frames(split, name)`. The loader checks membership before opening a clip. DAVIS test combines the ten held-out and ten external sequences. DAVIS and Xiph have distinct videos named bus. The tests check all 87 RGB sequence hashes and the stored file hashes. The ten frozen CIF center crops are local copies verified against arena_v2. The first eight HD files stay in the read-only dataset. The other four are the first 48 frames of [Xiph Derf](https://media.xiph.org/video/derf/y4m/) Vidyo 1, 3, 4 and Shields, decoded to RGB24 using PyAV. The manifest records the source URL and SHA-256 of both the range and .npy file. No DAVIS or video content enters radio calibration.

## Conventional source and rollback

`codec_r1.Link(codec, width, height, gop, preset)` supports x264, x265 and vvenc. The first two default to medium and VVEnc defaults to fast. Use `link.tx.fit(image, capacity)` to try a byte budget or `link.tx.trial(image, qp, scale)` for a chosen setting. `link.finish(candidate, crc, flip)` accepts the independent decoder outcome, applies a possible feedback error and appends one event. `link.step` wraps fitting and feedback and enforces the scheduled GOP boundary. `link.rx.display()` returns RGB8, holding the previous display on a failure. For the bit-level PHY use `link.transmit(candidate, m, ch, mode, flips)`. It passes the decoded TB directly to the receiver and treats zero padding as Annex B trailing bytes. The three codec tests include an end-to-end TDL-A run through this interface.

* Each trial replays the accepted raw I420 history through the unmodified encoder and verifies the previously transmitted prefix byte for byte. Rejected or discarded probes do not enter future references. No private ABI or slice renumbering is used. Replay cost grows with the accepted prefix length.
* AVC and HEVC use one reference, zero B frames and zero lookahead. QP zones start at index zero for x264 and one for x265 in these builds. Deblocking offsets 0,0 enable the default filter. Tests inspect the encoder SEI to verify the active tools before dropping the optional identification message. x264 veryslow requests subme 10 and reports 9 under constant QP. The ultrafast points retain the requested coding tools, so they are preset comparisons without reproducing the disabled V1 tools.
* VVEnc uses GOPSize 1 with an explicit P entry and a single L0 reference at distance one. It reads stdin and writes to Linux memory files. Each segment starts with POC0IDR. VVEnc 1.14 returns VVENC_ERR_NOT_SUPPORTED for reconfiguration, so a QP change starts a new IDR. Fitting first tries the accepted QP on a P picture. Replay declares the full GOP even for one available frame to keep the SPS stable. The wireless path checks VVEnc’s reconstructed 10-bit planes against PyAV.
* The one-byte header carries a two-bit scale index, an IDR bit and five parent digest bits. Dimensions are rounded to multiples of eight. Scale changes send an IDR including parameter sets. Downsampling uses area filtering and the RGB display uses bicubic interpolation. PyAV uses err_detect=explode. AVC and HEVC receivers keep independent decoder contexts. VVC buffers output, so the receiver replays the received prefix and flushes. The short digest can collide under erroneous feedback. Exact rollback tests assume correct feedback, with false ACK and false NACK available for sensitivity work.
* Outcomes are ok_full, ok_enh, hold_phy_crc, hold_ref_reject and hold_src_overflow. ok_enh is reserved for layered delivery. The single-layer codecs report ok_full on success.

## Error-free rate and distortion

See [the measured tables](source_rd_summary.md) and [the full records](source_rd_r1.json). Each suite has 11 methods and six QPs. Source rates include all transmitted parameter sets and omit optional encoder identification SEI. The JSON preserves the original Annex B lengths too. There is no transport padding or wireless header. Source GOPs are independently encoded. No scaling is used for this audit.

DCVC-RT counts real rANS streams with a fixed QP over each sequence. Monolithic and Full share identical quantized symbols. Full restarts the entropy coder after z and the first lattice stage and adds a four-byte header to each of the two packets. The audit decodes both streams for Full and uses this reconstruction for monolithic quality. The tests independently decode the monolithic representation on I and P frames at all six QPs and both sizes. I frames have four stages and P frames have two. BaseMAP fills missing stages with conditional means and encodes subsequent frames against its own decoded state. Its rate therefore differs from the sum of first-packet lengths on a Full trajectory.

Y, U and V PSNR use I420 with 255 peak. The weighted value is (6Y + U + V)/8 in dB. RGB8 PSNR, RGB MS-SSIM and LPIPS AlexNet use RGB reconstructions. Individual frame scores are averaged, with equal sequence weighting within a suite. BD uses exact integration of PCHIP polynomials over pairwise common support of the increasing rate-quality frontier. Log-rate differences are exponentiated for BD-rate. No extrapolation is performed. JSON null indicates no usable intersection. The realized bpp ranges vary by content and codec.

## Radio interface

```python
from arena_r1 import phy_r1 as p

trace = p.generate_channel_trace("unit", "TDLA_30kmh_8dB", T=120,
                                 n_re=1024, nr_rx=4, seed_idx=0, K1_delay=1)
ch = trace[0]
s, extra = ch.budget.sizes("ir")
max_bytes = p.cap(6, s)
errors = p.feedback("unit", "TDLA_30kmh_8dB", 0, eps_n2a=.001, eps_a2n=.01)
result = p.air(b"payload", 6, ch, mode="ir", flips=errors)
```

* The exact 13-entry subset uses MCS indices 0, 2, 4, 6, 8, 11, 13, 15, 18, 20, 22, 24 and 26 from [TS 38.214 V16.5.0 Table 5.1.3.1-1](https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/16.05.00_60/ts_138214v160500p.pdf). API indices run from 0 to 12. Grants count total RE. One slot-equivalent DMRS symbol is rounded to eight RE, with a minimum of eight. For 1024 total RE the split is 72 pilots and 952 data. Modes full, first, second and ir return layer symbols s and additional RV2 RE. The first allocation rounds three quarters of data RE to the nearest multiple of 24. Charge pilots once.
* [TS 38.104 V16.5.0 Table 5.3.2-1](https://www.etsi.org/deliver/etsi_ts/138100_138199/138104/16.05.00_60/ts_138104v160500p.pdf) gives 24 PRBs for 10 MHz at 30 kHz SCS, the default. Use scs_khz=15 for 52 PRBs at 10 MHz. Explicit n_prb=52 with 30 kHz represents 18.72 MHz occupied bandwidth, a nonstandard sensitivity case. Grants are aggregate time-frequency resources, potentially spanning slots.
* Profiles A and C use the normalized delays and powers in [TR 38.901 V16.1.0 Tables 7.7.2-1 and 7.7.2-3](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/16.01.00_60/tr_138901v160100p.pdf) with 100 and 300 ns delay spreads. Spatial covariance is exponential with adjacent correlations 0.6 TX and 0.4 RX. Proper-complex Gaussian taps have the full sampled Clarke covariance J0(2π fD Δt). A fractional-delay basis and 16-point FFT give the subband channels. Default T_csi is 2 ms, carrier 3.5 GHz and c is 3×10⁸ m/s. For 10, 30, 60 and 100 km/h the normalized Dopplers are 0.0648, 0.1944, 0.3889 and 0.6481. The precoder V(t−d) comes from the past subband SVD, d = K1_delay in 1, 2, 3.
* Seed indices 0 to 4 determine the fading, blockage and noise. The blockage process uses a per-clear-step onset probability of 1/18, uniform duration of 2–9 steps, uniform depth of 7–15 dB and random tilt up to ±3 dB across the band. The estimator uses the nominal prior without access to the random blockage depth.
* DMRS observations are unit-energy pilots on alternating precoded layers. Joint frequency-domain LMMSE interpolation uses the spatial and tap prior. The MMSE equalizer includes the residual receive covariance. QAM symbols cycle through all subbands. Gray mapping, scrambling, TB and CB CRC, segmentation, lifting, LDPC parity, rate matching, rate recovery and layered normalized min-sum operate on actual bits. RV0 success is retained during unnecessary retries. feedback returns two conditional flip pairs in NACK, ACK order. air reports receiver ack separately from tx_ack and flags undetected errors.
* ch.predicted_gamma and ch.predicted_db are delayed CSI. ch.gamma and ch.actual_db use current receive-side estimates. Use only the delayed values for transmitter decisions. gamma_eff_miesm maps linear SINRs to 10 log10(exp(mean(log(1+γ))) − 1) dB. This is the Gaussian information mapping specified for this experiment. dispersion returns (1 − (1+γ)⁻²) log₂²(e) per complex layer symbol. normal_bits sums layer capacities and dispersions over the grant. delta_ldpc(m, n_re, mode) gives measured AWGN threshold minus the 5% normal-approximation threshold in dB.
* [Calibration](mcs_cal_r1.json) uses unit-gain AWGN, ideal CSI, random payloads and no video or fading traces. The search uses 40-trial coarse probes and 400-trial final brackets of width at most 0.05 dB. The recorded upper endpoint has empirical BLER at most 5%. This is a Monte Carlo estimate. The field nack counts all wrong TBs, including CRC collisions tracked by undetected. The tables apply to the default DMRS overhead. Pilot-ratio sensitivity runs change the actual TBS and channel estimation, without recalibrating on fades.
