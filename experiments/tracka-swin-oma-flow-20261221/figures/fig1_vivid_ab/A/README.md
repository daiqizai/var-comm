# Candidate A — Path A: Preserved `VA-003` Framed-Platform Composition (`保留构图`)

## 1. Path & Composition Summary
- **Assigned Path**: `paths/A.md` (`路径 A：保留构图`) on primary visual asset **`VA-003` (`architecture.framed-platform`)**.
- **Display & Print Width**: Native **`516.0 pt × 292.0 pt`** (`182 mm` IEEE TCCN double-column width; `1032 × 584` scene half-bp units).
- **Preserved `VA-003` Structural Signature**:
  1. **Left Dual Input Column (`17.2%` width)**:
     - Top card (`input-0` / `input-object-0`): Embedded Kodak `kodim08_src.png` RGB source $\mathbf{x}$ $\to$ frozen `SwinJSCC` Encoder $E_\phi$ trapezoid $\to$ 3D layered feature tensor slices & nested rate mask ($k\in\{32,64,96\}$ active blue vs $320-k$ muted gray across $B=16$ subbands, $N_d=252$).
     - Bottom card (`input-1` / `input-object-1`): Open-loop nominal/stale scalar SNR $\gamma_{\mathrm{nom}}$ ($0$ feedback, 10-bit AGC) conditioning $E_\phi$, paired with the unitary QPSK payload scrambler polar constellation ring $s_{bd}\in\{\pm 1, \pm j\}$.
  2. **Central Dark-Framed 3-Module Platform (`58.9%` width, `#283E56` frame)**:
     - Preserves `VA-003`'s signature framed top module header bars, heterogeneous internal visual mechanisms, explicit inter-module dataflow arrows, bottom per-module role subtitles (`Pilot & RF Frontend`, `WL-DA Equalizer Engine`, `Latent & LoRA Decoder`), and overarching bottom platform title (`Dual-Domain Protocol & Analytical-Neural Receiver`).
     - **Module 1 (`2D Chu-CO-4Ring`)**: Exact 4-ring conjugate-orthogonal polar constellation ($r=[0.415, 0.778, 1.124, 1.400]$, $P=cv^\mathsf{T}$) $\to$ Frequency-to-16-pt-IFFT Time $0\,\text{dB}$ flat pilot column envelope ($u_4=1.96\le 2, G_{12}=0, \kappa=1$) $\to$ Physical RF link waveform & 5 alternative impairment capsules (`AWGN (10 dB)`, `Rapp PA`, `Impulsive`, `I/Q Skew`, `Stale Fading (Multipath)`).
     - **Module 2 (`Gated WL-DA Equalizer`)**: `VA-003`'s signature 3 stacked parallel estimator blocks (`Subband LMMSE`, `WL Conjugate Mirror`, `Circularity Gate (R-2)` $[0.0248, 0.0497]$) feeding the vertical `Direct Anchor` $S_{\mathrm{anchor}}$ fusion bar $\to$ I/Q conjugate ghost $x^*$ vector cancellation schematic ($S_{\mathrm{anchor}} = S_{\mathrm{LMMSE}} + \Delta S_{\mathrm{WL}}$) $\to$ bottom `64-Probe Operator TF` ($2$ layers, $d=128$, $\mathcal{O}((BR)^2 + BN_d)$).
     - **Module 3 (`Single-Pass` $\alpha$-LoRA)**: Zero-filled 320-ch latent $z_0$ splitting into dual-branch `1-Pass Refine` $\alpha\cdot A(z_0+\Delta z)$ and `Exact Bypass` $(1-\alpha)z_0$ (replacing `VA-003`'s search tree with true dual-branch latent blending) $\to$ locked `SwinJSCC` Decoder $D_\psi$ ($W_0$) with padlock + rank-24 hourglass matrices $W(\alpha) = W_0 + \alpha BA$ (`1 Shared Checkpoint`, continuous $\alpha\in[0,1]$).
  3. **Right Multi-Card Output Column (`17.6%` width)**:
     - Top card (`output-0`): Distortion endpoint $\hat{\mathbf{x}}(0)$ (`kodim08_det_a0.png` + matched `kodim08_det_a0_detail.png` ROI loupe, `22.02 dB / 0.3651` LPIPS-VGG).
     - Middle card (`output-1`): Perception endpoint $\hat{\mathbf{x}}(1)$ (`kodim08_perc_a1.png` + matched `kodim08_perc_a1_detail.png` ROI loupe, `21.76 dB / 0.3375` LPIPS-VGG), bridged to `output-0` by the vertical continuous $\alpha\in[0,1]$ gradient slider.
     - Bottom card (`output-2`): Key system metrics badge card (`1.56% pilots (0 dB PAPR)`, `0.00% clean saturation`, `6.6x faster (N_d=1020)`).

## 2. Representative Font & Equal-Width Scale Verification (`516 pt` Display Width)
Compared against `VA-003` (`1100 × 430` viewBox scaled to `516 pt` width, where `18–20` viewBox units correspond to `8.44–9.38 pt` Arial bold/regular):

| Role | `VA-003` Source (`@ 516 pt`) | Candidate A (`@ 516 pt` Native PDF/SVG) |
|---|---|---|
| Overarching / Platform Title | Arial Bold, `9.38 pt` (`20` vb) | TeX Gyre Heros / Arial Bold, `8.30–9.10 pt`, `#162638` |
| Column & Module Header Bars | Arial Bold, `8.44–8.91 pt` (`18–19` vb) | TeX Gyre Heros / Arial Bold, `6.60–7.50 pt`, `#162638` |
| Sub-block Titles & Equations | Arial Regular/Bold, `8.44 pt` (`18` vb) | TeX Gyre Heros + NewTXMath, `5.80–6.70 pt` |
| Secondary Tags & Micro-Labels | — (expanded technical detail) | TeX Gyre Heros Regular/Bold, `5.40–5.80 pt`, `#52657A` |

## 3. Reproduction Command
Run from inside `figures/fig1_vivid_ab/A/`:

```bash
/root/.liulu-isolated/cache/uv/archive-v0/n-TekyK3yW_EXu1r/bin/python3 build_candidate.py
```

### Dependencies
- `/root/.liulu-isolated/home/.local/bin/tectonic` (`--only-cached`, offline TeX Gyre Heros + NewTXMath)
- `/root/.liulu-isolated/cache/uv/archive-v0/n-TekyK3yW_EXu1r/bin/python3` (`pymupdf` 2.3+)
- Standalone Kodak assets in `./assets/` (synced automatically from `../../assets/`).

## 4. Automated & Visual QA Results
- `check_tikz_safety.py fig.tex`: **OK (`0` safety issues)**
- `check_tikz_visual.py fig.pdf --mode research --warnings-as-errors --text-plot-overlap`: **PASS (`0` errors, `0` warnings)**
- `parts/index.json`: **23** object-pruned semantic component SVGs verified non-empty with editable `<text>` elements.
- Downstream native Office/diagrams.net compatibility: `scene.json` verified compatible with `../../../scripts/figA0_native.py` (`.pptx` export intentionally deferred until A/B selection).
