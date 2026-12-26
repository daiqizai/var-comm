# NR Soft-DDCM

**Generative image transmission over 5G NR with a frozen diffusion model**

[IEEE double-column PDF](paper/main_double.pdf) · [Single-column PDF](paper/main_single.pdf) · [LaTeX source](paper/paper_body.tex) · [Measurements](results/)

A 512 × 512 image is encoded as a sequence of signed Walsh–Hadamard innovations.
The transmitter mirrors the clean diffusion trajectory and groups decisions into
three packets. Each packet has its own CRC and rate-matched NR codeblock. If a
CRC fails, the receiver can still use the decoder's bit log odds to infer the
innovation. The recursive posterior takes linear time in the atom length and
requires no stored dictionary.

The default link sends 4,224 information bits in 6,144 QPSK resource elements
(REs). A slow-SNR feedback bit selects between uniform protection and extra
protection for the first packet. The optional HARQ experiment spends another
1,024 REs on a selected failed packet and reports its expected cost separately.

## Verify on CPU

Use Python 3.10 or newer on Linux with Bash and g++. The CPU tests and paper
generators run without image datasets, pretrained models, BPG or CUDA.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[verify]'
PY=python bash scripts/bootstrap_workspace.sh
```

The bootstrap builds `build/nr_decode.so` from `csrc/nr_decode.cpp`, runs pytest,
then regenerates the tables. The test suite generates all seven tables and
`metrics_macros.tex` in isolation and compares the bytes **before** the
bootstrap updates the manuscript. Importing the package does not compile code.
The first LDPC block automatically builds a missing or outdated library.

With dependencies already installed, run directly from the checkout.

```bash
export PYTHONPATH="$PWD/src"
python -m pytest -q
python scripts/derive_tables.py
python scripts/plot_figures.py
```

The tests compare the recursive posterior with dense and FWHT references, sum
the conditional risk over every signed atom, and exercise both NR base graphs.
A seeded −2 dB trial checks recovery after RV0 fails. A small CPU channel test
covers TDL-C, Type-1 DMRS and the Wiener estimator. Schedule tests use a
deterministic stand-in denoiser to isolate the packet and trajectory logic.

## Build the manuscript

The generators read the archived JSON and NPZ files in `results/`. Figure 1 is
a separate [TikZ source](paper/figures/fig1_system_architecture.standalone.tex)
with a supplied PDF. Figures 2–6 are generated as vector or image-backed PDFs
and 300 dpi PNGs. Use Tectonic from the paper directory so the IEEEtran class,
bibliography style and relative figure paths resolve together.

```bash
python scripts/derive_tables.py
python scripts/plot_figures.py
(cd paper && tectonic main_double.tex && tectonic main_single.tex)
```

Tectonic needs a populated bundle cache or network access on first use. The
archived measurements produce 13 double-column pages and 27 single-column
pages. To inspect the tables without changing the paper, run
`python scripts/derive_tables.py --output outputs/tables`.

## Code map

| Location | Responsibility |
| --- | --- |
| [hadamard_posterior.py](src/nr_soft_ddcm/hadamard_posterior.py) | Normalized FWHT, LSB-first bit order, dense and transform references, Kronecker posterior and zero-bit interpolation |
| [ddcm_trajectory.py](src/nr_soft_ddcm/ddcm_trajectory.py) | Frozen SD-v1.5, shared signs and permutations, closed-loop quantization and reconstruction |
| [ldpc_3gpp.py](src/nr_soft_ddcm/ldpc_3gpp.py) | TS 38.212 single-block BG1/BG2, rate matching, lifted parity checks, M0–M3 calibration and RV combining |
| [link.py](src/nr_soft_ddcm/link.py) | Three-stage allocation, CRC decisions, feedback and selective retransmission |
| [phy_ofdm_3gpp.py](src/nr_soft_ddcm/phy_ofdm_3gpp.py) | Paired four-subband fading, 24-tap TDL-C, MIMO-OFDM, DMRS, 2D Wiener CSI and likelihood demapping |
| [baselines.py](src/nr_soft_ddcm/baselines.py) | BPG, quantized and analog SD-VAE, SwinJSCC with SNR and rate adaptation, repetition and uncoded controls |
| [metrics.py](src/nr_soft_ddcm/metrics.py) | PSNR, MS-SSIM, LPIPS-Alex, DISTS, DINOv2, CLIP-I, CLIP-T and ConvNeXt-Tiny Top-1 |
| [env.py](src/nr_soft_ddcm/env.py), [datasets.py](src/nr_soft_ddcm/datasets.py), [experiment.py](src/nr_soft_ddcm/experiment.py) | Paths, decoder build, cohort selection, shared models and calibration setup |
| `src/py3gpp/`, `src/swinjscc_backbone/`, `configs/` | Vendored implementations, base-graph CSVs and the frozen nested SwinJSCC channel order |
| `scripts/`, `tests/`, `results/`, `paper/` | Experiment entry points, CPU checks, archived results and manuscript sources |

### Receiver conventions

Positive LLRs favor zero. Each block stores its index least-significant bit
first, then its sign. The posterior is exact under the product bit model.
Set γ to 0 for the conditional mean, 1 for the MAP atom or an intermediate
value such as 0.75 to restore energy without transmitting more bits.

```python
import torch
from nr_soft_ddcm.hadamard_posterior import z_gamma

llr = torch.randn(1, 16, 11)  # one step, 16 blocks, 10 index bits plus a sign
innovation = z_gamma(llr[..., :-1], llr[..., -1], gamma=0.75)
assert innovation.shape == (1, 16, 1024)
```

`Trajectory(models, (total, active, M))` accepts a positive active prefix
and a block count that divides the 16,384 latent coordinates. For other
schedules, up to two trailing pad bits equalize the three packet lengths.
Inactive steps use deterministic DDIM updates.

| Total steps | Active steps | M | Atom length | Bits per stage |
| ---: | ---: | ---: | ---: | ---: |
| 28 | 24 | 16 | 1024 | 1408 |
| 16 | 12 | 32 | 512 | 1280 |
| 12 | 9 | 32 | 512 | 960 |
| 8 | 6 | 64 | 256 | 1152 |

## Reproduce the experiments on GPU

Install a matched CUDA build of PyTorch and torchvision, then install the full
editable environment. The runners use the first visible GPU. The reference
latencies were measured on an A800 and vary with hardware and software.

```bash
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0
export NR_DDCM_DATA_DIR="$PWD/data"
export NR_DDCM_WEIGHTS_DIR="$PWD/weights"
export BPGENC_BIN=bpgenc
export BPGDEC_BIN=bpgdec
```

These paths are the defaults. BPG 0.9.8 executables may also be specified by
absolute path. Make their shared libraries available to the system loader.
The following inputs are supplied locally by the experimenter.

| Relative to the data directory | Contents |
| --- | --- |
| `kodak/kodim01.png` … `kodak/kodim24.png` | Original Kodak images, center-cropped to 512 × 512 |
| `val_500.npy` | Disjoint uint8 NCHW validation array at 256 × 256. The first 16 images form Cal16 |
| `ext100/images.npy`, `ext100/labels.npy` | Ordered uint8 ImageNet images at 256 × 256, NCHW or NHWC, and a vector of zero-based 1000-class indices. The first 100 pairs form Ext100 |
| `coco2017/val2017/`, `coco2017/annotations/captions_val2017.json` | COCO validation images and captions, selected by ascending image ID with short edge at least 420 px |

Use the original ordered Cal16 and Ext100 cohorts for numerical comparisons.
Their image arrays are absent from the archive. A different selection changes
calibration and scores.

| Relative to the weights directory | Contents |
| --- | --- |
| `sd15/` | Diffusers SD-v1.5 export with `vae`, `unet`, `scheduler`, `tokenizer` and `text_encoder` subdirectories |
| `dinov2_vits14_pretrain.pth` | DINOv2 ViT-S/14 state dictionary |
| `ViT-L-14.pt` | OpenAI CLIP TorchScript model |
| `convnext_tiny-983f1562.pth` | torchvision ImageNet classifier |
| `SwinJSCC_w_SAandRA_AWGN_HRimage_cbr_psnr_snr.model` | Official SwinJSCC SA&RA checkpoint |
| `dists.pt` | Optional DISTS alpha and beta tensors when the package weights are unavailable |

LPIPS and DISTS use torchvision's AlexNet and VGG16 weights. Populate the
PyTorch model cache before an offline run. The frozen SwinJSCC channel order
is supplied in [swin_nested_template.json](configs/swin_nested_template.json).

**The runners replace the corresponding files in `results/`.** Run the
syndrome study before HARQ to refresh the fitted M3 parameters. Regenerate
the tables and figures after a complete run.

```bash
python scripts/run_kodak_ablation.py
python scripts/run_syndrome_and_coco.py
python scripts/run_cross_paradigm_and_tdlc.py
python scripts/run_harq_and_fast_trajectory.py
```

| Study | Output files in `results/` |
| --- | --- |
| Kodak and Ext100, Cal16 allocation, seven SNRs, noisy feedback and γ sweep | `kodak24_main.json`, `adaptive_7snr.json`, `visual_plates.npz` |
| Single-stage corruption, M0–M3 reliability, COCO captions and operator timing | `syndrome_and_coco100.json` |
| Matched resource budgets, multiple rates, 16-QAM and estimated CSI | `cross_paradigm_and_tdlc.json`, `cross_paradigm_visuals.npz` |
| RV0 + RV2 and four schedules | `harq_and_fast_trajectory.json` |

The link simulator uses the Type-1 Comb-2 pilot layout with deterministic
pilot symbols. BPG one-shot scores use a source-mean fallback on outage.
HARQ reports a receiver-available gray fallback and records source-mean
scores separately. CLIP-T requires captions and Top-1 requires labels.
Paired confidence intervals use 5,000 image resamples after averaging repeated
channel trials within each image.

## Third-party material

The bundled [py3gpp 0.6.0](https://github.com/catkira/py3gpp) sources retain
their [AGPLv3 license](src/py3gpp/LICENSE). The LDPC modules use Python's
standard-library resource loader. The SwinJSCC backbone and IEEEtran files
retain their upstream notices. Model checkpoints and datasets are distributed
separately by their respective providers.
