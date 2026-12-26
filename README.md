# Kronecker spatial–spectral semantic communication

**Decoder-free recognition and covariance-matched generative reconstruction from one wireless transmission.**

[IEEEtran paper](paper/main_double.pdf) · [Single-column paper](paper/main_single.pdf) · [Verified tables](paper/tables) · [Adapter checksums](checkpoints/SHA256SUMS)

A representation autoencoder (RAE) maps a 256 × 256 image to a 16 × 16 grid of 768-dimensional tokens. A spatial DCT and a feature covariance eigenbasis separate information used by spatial averaging from local detail. The transmitter spends a fixed budget of complex channel symbols on these coefficients.

At **4,096 symbols**, a rectangular support sends 32 feature directions at each spatial frequency. The staircase sends 542 at DC and 30 at each of the other 255 frequencies. Both use exactly 8,192 real coordinates. On Ext200 at 4 dB, the Train10K staircase gives **56.5%** decoder-free Top-1, **33.5%** decoded Top-1 and **0.477** LPIPS. [Table VII](paper/tables/tab7_staircase_and_highdoppler.tex) gives the paired comparisons. Pixel fidelity remains a tradeoff.

[View the system architecture (PDF)](paper/figures/fig1_system_architecture.pdf)

## Verify the release on CPU

Use Python 3.10 or newer, a C++ compiler with shared-library support, Bash and GNU sha256sum. Run commands from the repository root. Verification uses the included measurements and adapters and requires no image datasets or pretrained backbones.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[verify]'
export PY="$(command -v python)"
bash scripts/bootstrap_workspace.sh
```

The bootstrap checks all three adapter hashes, builds `build/nr_decode.so` with `g++ -O3 -shared -fPIC`, runs pytest and compares all eight generated LaTeX files in memory. The NR decoder also rebuilds on first use or after a source change.

With dependencies already installed, use the source tree directly.

```bash
export PYTHONPATH="$PWD/src"
python -m pytest -q
python scripts/derive_tables.py --check
```

The tests exercise Parseval energy conservation, DC pooling and rank, support budgets, posterior covariance, temperature-dependent subspace distortion, and zero-gate identity. They also test simulated SISO and SIMO combining, pilot interpolation, noiseless LDPC decoding, adapter gradients and checkpoint compatibility.

## Rebuild the paper

```bash
python scripts/derive_tables.py
python scripts/plot_figures.py
tectonic paper/main_double.tex
tectonic paper/main_single.tex
```

The table generator reads the five JSON reports in [results](results). It writes seven tables and [numerical macros](paper/tables/metrics_macros.tex). Use `--out DIR` for a separate build. The figure generator also reads `cross_paradigm_visuals.npz` and renders Figures 2–5 as PDF and PNG. The [Figure 1 source](paper/figures/fig1_system_architecture.standalone.tex) and its PDF are included separately. Both IEEEtran entry points use [the same body](paper/paper_body.tex) and bibliography. Tectonic needs a populated TeX cache or network access for its initial bundle. The verified double-column build has 13 pages.

## Signal path

1. **Analysis and selection.** Standardize the RAE tokens and apply the two orthonormal transforms. Estimate coefficient second moments on training data. Drop groups of feature directions on Val32 to measure visual and semantic utility. Normalize the selected power weights to unit mean.
2. **Transmission.** Pair adjacent real coordinates into I/Q symbols. The Rayleigh benchmark shares the same fading and noise draws across methods, with one fade per 16 resource elements. The wideband experiments use 30 kHz subcarrier spacing, 300 ns delay spread and a 4.5 GHz carrier.
3. **Estimation.** With estimated channel power $q = \lVert\hat h\rVert^2$, symbol power $p$ and per-antenna CSI error variance $\sigma_e^2$, reliability is $p q / [p(q + \sigma_e^2) + N_0]$. Projection onto the matched-filter direction contributes a factor of $q$ to error variance. It cancels in the scalar estimate. There is no additional receive-antenna factor.
4. **Path A.** Invert the linear estimate and pool the raw tokens. A distilled 1,000-class linear probe, gallery cosine retrieval and a border-contrast foreground mask run without pixel decoding. Only DC contributes to the pooled vector, with scale 1/16. The mask uses spatial detail.
5. **Path B.** A rank-16 conditional CovAlign DiT predicts a gated residual. At initialization the zero gate returns the linear estimate. The endpoint adds independent noise with coefficient variance `tau_noise² × prior_variance × (1 − reliability)`. Each shifted-time step projects the residual onto uncertain modes before the frozen ViT decoder reconstructs the image.

| TDL-C protocol | PRBs | Reserved symbols, zero-based | Reserved overhead | Payload / data REs |
| --- | ---: | --- | ---: | ---: |
| 60 km/h, rectangular | 29 | 2 and 11 | 14.29% | 4,096 / 4,176 |
| 120 km/h, staircase | 27 | 6 | 7.14% | 4,096 / 4,212 |

Both use Type-1 comb pilots and frequency–time Wiener estimation. The active pilot fraction is half the reserved fraction. The dual-pilot experiment uses unit-RMS payloads. The single-pilot experiment uses ensemble power normalization.

## Repository guide

| Location | Contents |
| --- | --- |
| [basis.py](src/kronecker_rae/basis.py), [lmmse.py](src/kronecker_rae/lmmse.py) | Kronecker analysis and synthesis, allocations, channel and Path A |
| [bridge.py](src/kronecker_rae/bridge.py), [models.py](src/kronecker_rae/models.py) | Conditional adapters, samplers and pretrained model loading |
| [phy_ofdm_3gpp.py](src/kronecker_rae/phy_ofdm_3gpp.py) | OFDM slots, pilot generation and CSI estimation |
| [baselines.py](src/kronecker_rae/baselines.py), [ldpc.py](src/kronecker_rae/ldpc.py), [csrc](csrc) | SwinJSCC SA/RA, SD-VAE DCT, BPG, QPSK and NR LDPC |
| [data.py](src/kronecker_rae/data.py), [metrics.py](src/kronecker_rae/metrics.py), [env.py](src/kronecker_rae/env.py) | Cohorts, paired intervals, evaluation and portable paths |
| [experiments](src/kronecker_rae/experiments), [scripts](scripts) | Shared training and evaluation protocols and command-line entry points |
| [src](src), [configs](configs) | NYU RAE stage one and utilities, CovAlign, py3gpp, SwinJSCC, decoder configurations and the nested channel template |
| [tests](tests), [paper](paper) | CPU verification and manuscript sources |

## Released adapters

The files contain only trainable tensors. Full SHA-256 digests are in [SHA256SUMS](checkpoints/SHA256SUMS). Load a matching base model and use `kronecker_rae.models.load_adapter` before freezing it. The linear probe is refitted from training features and ConvNeXt-Tiny logits.

| Checkpoint under `checkpoints/` | Training | Initialization |
| --- | --- | --- |
| `isotropic_cond_flow_lora16.pt` | Train6K, 1,800 steps | CovAlign DiT-B, conditional flow |
| `rectangular_anisobridge_train4k.pt` | Train4K, 1,200 steps | CovAlign DiT-B, zero residual gate |
| `staircase_anisobridge_train10k.pt` | Train10K, 800 steps | Rectangular adapter, 520 staircase and 280 rectangular batches |

## GPU training and evaluation

Install the experiment dependencies in a CUDA-enabled PyTorch environment with bfloat16 support. Supply the datasets and trusted pretrained weights separately. The BPG baseline uses the BPG 0.9.8 command-line tools. Directory variables default to the paths below, and executable names resolve through PATH.

```bash
python -m pip install -r requirements.txt
export KRON_RAE_DATA_DIR="$PWD/data"
export KRON_RAE_WEIGHTS_DIR="$PWD/weights"
export BPGENC_BIN=bpgenc
export BPGDEC_BIN=bpgdec
export CUDA_VISIBLE_DEVICES=0
```

### Data layout

| Relative path in the data directory | Required content |
| --- | --- |
| `train_15k.npy`, `val_500.npy` | Ordered ImageNet uint8 RGB arrays, N × 3 × 256 × 256 |
| `ext400/original_u8.npy`, `ext400/cohort.json` | 400 images and aligned `cohort.selected` entries with `id` of the form `synset/filename`. Entries 200–399 form Ext200. |
| `kodak/kodim01.png` through `kodak/kodim24.png` | Original Kodak images, square center crop and resize |
| `coco/val2017/`, `coco/annotations/captions_val2017.json` | COCO 2017 validation images and captions. Select the first 100 eligible images in image-ID order with short side at least 420 pixels. |

Val64 selects spatial grids. Its first 32 images calibrate utility and select adapters, and its first 16 select LDPC rates by mean PSNR. The paired benchmark uses the supplied SwinJSCC channel order and reports sensitivity on the 193 images disjoint from its calibration IDs.

### Weight layout

Place the following under `KRON_RAE_WEIGHTS_DIR`. The RAE loader prefers ViTXL when both decoders are present. Match the decoder to the run being compared. The archived grid report identifies the ViT-B decoder.

```text
dinov2_wreg_base/                     Hugging Face model and image processor
rae_collections/decoders/dinov2/wReg_base/
    decB_ganv3/dinov2_decoder.pt
    ViTXL_n08/model.pt                optional alternative
covalign_rae/
    stats/dinov2/{whitener_diag.pt,whitener_zca.pt,moments.pt}
    checkpoints/main_400k_fp32/dit_b_dinov2_covalign_fp32_400k.pt
sd15_fp16/{vae,tokenizer}/
SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model
convnext_tiny-983f1562.pth
dinov2_vits14_pretrain.pth
ViT-L-14.pt                           OpenAI CLIP TorchScript
torch/hub/checkpoints/{alexnet-owt-7be5be79.pth,vgg16-397923af.pth}
```

### Run the protocols

**These commands replace the corresponding reports and trained adapters.** Use a separate checkout to preserve the verified release and its checksum manifest. The two evaluation commands can use the shipped rectangular adapter immediately. Staircase training also starts from that adapter.

```bash
python scripts/train_isotropic_and_phase.py
python scripts/train_rectangular_bridge.py
python scripts/run_cross_paradigm_and_coco.py
python scripts/run_rdp_tdlc_and_latency.py
python scripts/train_staircase_and_highdoppler.py
```

| Command | Outputs under `results/` |
| --- | --- |
| `train_isotropic_and_phase.py` | `spatial_spectral_phase.json` |
| `train_rectangular_bridge.py` | `rectangular_anisobridge.json` |
| `run_cross_paradigm_and_coco.py` | `cross_paradigm_and_coco100.json`, `cross_paradigm_visuals.npz` |
| `run_rdp_tdlc_and_latency.py` | `rdp_tdlc_and_latency.json` |
| `train_staircase_and_highdoppler.py` | `staircase_and_highdoppler.json` |

The rectangular run logs the perceptual term through a detached inverse. The staircase run backpropagates through the frozen affine inverse and decoder. The paired SD-VAE baseline sends radial DCT coefficients and combines repetitions. The exploratory grid study also records an SD-VAE PCA fit on test moments, excluded from the paired benchmark.

The evaluator reports PSNR, MS-SSIM, LPIPS, DISTS, DINOv2 ViT-S/14 CLS cosine, CLIP-I, CLIP-T where captions exist, and ConvNeXt-Tiny Top-1 where labels exist. Paired percentile intervals use 5,000 image resamples with fixed channel draws. Active NMSE recomputes the ratio of sums in each resample. The byte-level guarantee applies to table generation from the archived reports. Retraining and latency measurements depend on the hardware, software versions, and exact input cohorts.
