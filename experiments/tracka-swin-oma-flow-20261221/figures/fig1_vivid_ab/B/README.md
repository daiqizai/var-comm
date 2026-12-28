# Candidate B (`路径 B：重组构图`) — Fig. 1 System Architecture & Dual-Domain Transceiver Protocol

## 1. Path & Composition Rationale (`paths/B.md` on Primary Asset `VA-003`)
- **Assigned Path**: `paths/B.md` (**路径 B：重组构图** — reorganize zones, flow direction, and overall aspect proportions around one visual baseline while preserving design grammar and heterogeneous vector schematics).
- **Primary Visual Asset**: `VA-003` (`architecture.framed-platform`, `1100 × 430` baseline).
- **Inherited Visual Grammar & Reorganized Structure**:
  - **Top Tier — Framed End-to-End Physical Signal & Tensor Ribbon (`y = 52..312`)**: Inherits `VA-003`'s signature dark-slate outer **Framed Multi-Mechanism Platform** (`#283E56`) flanked on the left by narrow stacked input cards (`Source x` Kodak `kodim08` RGB + `Scalar CQI` nominal/stale $\gamma_{\mathrm{nom}}$ with `0 CSI fb.`) and on the right by multi-mode reconstruction outputs (`Distortion` $\hat{\mathbf{x}}(0)$ and `Perception` $\hat{\mathbf{x}}(1)$ with golden ROI windows, magnified detail loupes, and a continuous vertical $\alpha \in [0,1]$ slider). Inside the framed transceiver ribbon, objects are rendered as rich physical/tensor schematics: frozen `SwinJSCC Encoder` $E_\phi$ trapezoid, **3D isometric stacked feature tensor cube** ($k \in \{32,64,96\}$ active blue slices vs. $320-k$ unsent gray slices + 10-bit AGC), **$16 \times 256$ subband-symbol frame matrix** (4 colored Chu-4Ring pilot columns + 252 QPSK payload mosaic), **Dual-Mode Single-Carrier / 16-pt OFDM RF Chamber** (exact Rapp SSPA AM/AM saturation knee curve + 5 alternative physical RF test link badges), **Gated WL-DA Equalizer** mini-circuit, and **Rank-24 $\alpha$-LoRA SwinJSCC Decoder** $D_\psi$.
  - **Cross-Tier Callout Corridor (`y = 299..354`)**: Numbered semantic badges **`1`**, **`2`**, **`3`** drop orthogonal color-coded dashed callout tracks directly from the top pipeline into the three mechanism cards below without crossing any text.
  - **Bottom Tier — Three High-Visual-Density Mechanism Deep-Dive Cards (`y = 354..778`)**: Inherits `VA-003`'s structural header bars, semantic sub-canvases, and parallel-engines-to-fusion architecture:
    1. **Card 1 (`Waveform-Invariant 2D Chu-CO-4Ring & Unitary QPSK Payload Scrambling`)**: Exact 4-ring `CO4` polar constellation ($r = [0.415, 0.778, 1.124, 1.400]$, $v^\mathsf{T}v = 0$), 16-pt IFFT time-domain envelope contrasting flat `0.0 dB` Chu waveform against a `12.0 dB` coherent-ramp spike across the PA saturation knee, outer-product pilot bank formulas ($P = c v^\mathsf{T}$, $u_4 = 1.96 \le 2$, $G_{12} = 0$, $\kappa = 1$, $0$ learned params), and 4-point unitary QPSK scrambling ring ($s_{bd} \in \{\pm 1, \pm j\}$).
    2. **Card 2 (`Direct-Anchored Gated WL-DA & Conjugate Mirror Cancellation`)**: I/Q plane before/after conjugate mirror $y = \mu x + \nu x^* + w$ suppression, validation-calibrated circularity gate ($R-2$ DOF, $[0.0248, 0.0497]$, `0.00%` clean false trigger, `100%` I/Q-skew activation), `VA-003`-style parallel `(1 - g_WL) Subband LMMSE` + `g_WL(S_WL - S_LMMSE)` engines feeding the `Direct Anchor` fusion block, and `64-Probe Operator Transformer` ($2$ layers, $d=128$, $\mathcal{O}((BR)^2 + B N_d)$, $6.6\times$ faster vs. ICL).
    3. **Card 3 (`Single-Pass Continuous α-Refinement & Rank-24 Decoder LoRA Adaptation`)**: Parallel latent bypass $(1-\alpha)z_0$ $\oplus$ single-pass refinement $\alpha\mathcal{A}(z_0+\Delta z)$ highway, locked weight matrix $W_0$ + rank-24 low-rank hourglass triangles $+\alpha\mathbf{B}\mathbf{A}$ ($1$ shared checkpoint), and continuous `(PSNR, LPIPS-VGG)` Pareto trajectory arc ($\alpha: 0 \to 1$) alongside `kodim08` Rapp PA endpoints (`22.02 dB / 0.3651` at $\alpha=0$, `21.76 dB / 0.3375` at $\alpha=1$).

## 2. Typography & 516 pt (`182 mm`) IEEE Double-Column Scale Verification
Native PDF/SVG page dimensions are `516.0 pt × 410.0 pt` (`1032 × 820` half-bp scene units, exact `1:1` IEEE double-column width `516 pt` without downscaling shrinkage):

| Role | Source `VA-003` (`468 pt` baseline) | Candidate B (`516 pt` exact 1:1) | Font Family / Weight / Style |
|---|---|---|---|
| Global Figure Banner | — | `9.6 pt` (`19.2` units) | TeX Gyre Heros / Arial Bold (`#162638`) |
| Platform & Card Headers | `8.08–8.51 pt` (`19–20` vb) | `6.7–6.8 pt` (`13.4–13.6` units) + `6.1 pt` subtitle | TeX Gyre Heros / Arial Bold (`#162638`, `#1B5AA3`, `#117864`, `#B8500B`) |
| Primary Module / Formula Text | `7.66 pt` (`18` vb) | `6.0–6.6 pt` (`12.0–13.2` units) | TeX Gyre Heros / Arial Bold & Regular + NewTXMath Italic/Roman |
| Sub-annotations & Badges | `6.5–7.2 pt` | `5.1–5.9 pt` (`10.2–11.8` units) | TeX Gyre Heros / Arial Bold & Regular (`#52657A`, semantic accents) |

## 3. Standalone Reproduction & Verification Commands
Run from `figures/fig1_vivid_ab/B/`:

```bash
/root/.liulu-isolated/cache/uv/archive-v0/n-TekyK3yW_EXu1r/bin/python3 build_candidate.py
/root/.liulu-isolated/cache/uv/archive-v0/n-TekyK3yW_EXu1r/bin/python3 \
  /root/.liulu-isolated/home/.gemini/config/skills/tikz-diagrams/scripts/check_tikz_safety.py fig.tex
/root/.liulu-isolated/cache/uv/archive-v0/n-TekyK3yW_EXu1r/bin/python3 \
  /root/.liulu-isolated/home/.gemini/config/skills/tikz-diagrams/scripts/check_tikz_visual.py \
  fig.pdf --mode research --warnings-as-errors --text-plot-overlap
```

- **Deliverables**: `build_candidate.py`, `scene.json` (verified compatible with `scripts/figA0_native.py` for downstream native `.pptx` / `.drawio` export if selected), `fig.tex`, `fig.pdf` (1-page `516 × 410 pt` vector PDF), `fig.svg` (editable `<text>` elements + native SVG `<linearGradient>` shadings), `fig.png` (`600 DPI`), `assets/*.png`, and `parts/index.json` + 13 non-empty semantic component SVGs in `parts/`.
- **Unresolved Issues**: None (`0` errors and `0` warnings under `check_tikz_safety.py` and `check_tikz_visual.py --mode research --warnings-as-errors --text-plot-overlap`).
