# Fig. 1 System Architecture Task Brief (`vivid-architecture-diagram-skill`)

## 1. User Goal & Language
- Redesign **Fig. 1 (`System Architecture & Dual-Domain Transceiver Protocol`)** for our IEEE TCCN manuscript into a high-visual-density top-conference architecture diagram.
- **In-figure language**: **English** (required for IEEE journal manuscript submission; keep exact mathematical symbols and domain terms).
- **Display & comparison width**: `516 pt` (`182 mm` IEEE double-column width).
- **Primary Visual Asset**: **`VA-003` (`architecture.framed-platform`)** located at `/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/tools/skills/vivid-illustration-skill/architecture/source-variants/framed-platform-svg/` (preview copied to `../original.png`).
- **Crucial Graphic Density Requirement**: Do NOT degrade objects into plain text boxes! Include rich, authentic vector schematics/pictograms (e.g., 3D/layered latent feature tensor slices for $k\in\{32,64,96\}$ active vs $320-k$ unsent channels, 4-ring polar constellation with exact radii $r=[0.415,0.778,1.124,1.400]$, dual-domain frequency/time 0 dB flat pilot envelope vs high-PAPR clipping contrast, I/Q conjugate mirror $y=\mu x+\nu x^*$ vector cancellation schematic, parallel LMMSE + gated WL fusion engine, low-rank $+\alpha\mathbf{B}\mathbf{A}$ rank-24 bottleneck icon, and real embedded Kodak `kodim08` source + $\alpha=0 / \alpha=1$ detail crops from `../../assets/`).

## 2. Exact Scientific Facts & Objects (Zero Fabrication)
1. **Source & Encoder (TX)**:
   - Input RGB image $\mathbf{x}$, encoded by frozen/pretrained `SwinJSCC Encoder` $E_\phi$ conditioned only on nominal or stale scalar SNR $\gamma_{\mathrm{nom}}$ (zero instantaneous channel feedback).
   - Nested rate mask selects $k\in\{32,64,96\}$ active channels out of $320$ ($320-k$ unsent), interleaved across $B=16$ subbands ($N_d=252$ data symbols + $R=4$ pilot probes per subband = $256$ symbols/subband, $1.56\%$ pilot overhead, plus protected 10-bit frame AGC).
2. **Mechanism 1 — Dual-Domain `2D Chu-CO-4Ring` Pilot Bank & Unitary QPSK Payload Scrambling**:
   - Outer-product pilot matrix $P = c v^\mathsf{T}$ with 16-point Chu subband column $c_b = \exp(-j\pi b^2 / 16)$ and 4-ring conjugate-orthogonal probe vector $v$ at exact radii $r = [0.415, 0.778, 1.124, 1.400]$ ($u_4 = 1.96 \le 2$, $G_{12} = 0$, Gram condition $\kappa = 1$, $0$ learned pilot parameters).
   - Unitary 16-point IFFT preserves **0 dB per-column pilot PAPR** in both single-carrier and multicarrier OFDM links (same radial PA law in both domains).
   - Payload symbols are multiplied by deterministic **unitary QPSK scrambling** $s_{bd}\in\{\pm 1, \pm j\}$ (sign flips & I/Q swaps, bit-exact inverse) to suppress source noncircularity before the channel ($0.00\%$ clean-link WL gate false saturation vs $100\%$ I/Q-skew activation).
3. **Physical RF Link Families (Alternative Test Impairments, NOT Sequential)**:
   - Single-carrier or 16-subband OFDM RF link tested under 5 physical families: `AWGN (10 dB)`, `Rapp SSPA + AM/PM`, `Middleton-A Impulsive`, `I/Q Imbalance`, and `Multipath + Stale CQI`.
4. **Mechanism 2 — Direct-Anchored Gated `WL-DA` Equalizer**:
   - Validation-calibrated circularity & pilot-fit gate $g_{\mathrm{WL}} \in [0,1]$ ($R-2$ noise DOF, threshold $[\tau_{\mathrm{low}}, \tau_{\mathrm{high}}] = [0.0248, 0.0497]$).
   - Parallel analytical paths fuse `Subband LMMSE` $(1-g_{\mathrm{WL}})$ smoothing and `Widely-Linear (WL) Conjugate Correction` $g_{\mathrm{WL}}(S_{\mathrm{WL}} - S_{\mathrm{LMMSE}})$ into direct anchor $S_{\mathrm{anchor}} = S_{\mathrm{LMMSE}} + \Delta S_{\mathrm{WL}}$.
   - Refined by a lightweight **64-probe Operator Transformer** ($2$ layers, $d=128$, radial polynomial + gated symbol residual), followed by inverse QPSK descrambling; total complexity $\mathcal{O}((BR)^2 + B N_d)$ (linear in payload length $N_d$, $6.6\times$ faster than full-frame ICL at $N_d=1020$).
5. **Mechanism 3 — Single-Pass Continuous $\alpha$-Refinement & Rank-24 LoRA Decoder**:
   - Zero-filled 320-channel latent $z_0$ splits into `One refinement pass` $\alpha\cdot \mathcal{A}(z_0 + \Delta z)$ and `Exact Bypass` $(1-\alpha)z_0$, summed into `SwinJSCC Decoder` $D_\psi$ with rank-24 LoRA weights $W(\alpha) = W_0 + \alpha\mathbf{B}\mathbf{A}$ (one shared checkpoint, continuous $\alpha\in[0,1]$).
   - Dual endpoints on the same Rapp PA reception of `kodim08`:
     - $\alpha=0$: **Distortion endpoint** $\hat{\mathbf{x}}(0)$ (`22.02 dB / 0.3651 LPIPS-VGG`, exact distortion bypass)
     - $\alpha=1$: **Perceptual endpoint** $\hat{\mathbf{x}}(1)$ (`21.76 dB / 0.3375 LPIPS-VGG`, crisper textures)

## 3. Semantic Color Palette (Consistent with Manuscript `Fig. 2–7`)
- Deep Ink / Text / Framing: `#162638` (primary ink), `#283E56` (platform frame / wires), `#52657A` (secondary labels)
- Mechanism 1 (Pilot & Scrambling): Royal Blue `#1B5AA3` (soft tint `#EEF5FD`, border `#4D88C8`)
- Mechanism 2 (Gated WL-DA Equalizer): Emerald Teal `#117864` (soft tint `#EDF9F5`, border `#429B86`)
- Mechanism 3 ($\alpha$-Refinement & LoRA): Warm Amber `#B8500B` (soft tint `#FFF6EC`, border `#D4833E`)
- RF Impairments / High-PAPR Warning: Crimson Rose `#B2182B` (soft tint `#FDF2F4`, border `#D699A5`)
- 4-Ring Probes: `#B2182B` ($r_1$), `#C97A10` ($r_2$), `#117864` ($r_3$), `#1B5AA3` ($r_4$)

## 4. Local Execution & Delivery Contract (A800 Container Notes)
- Chromium/Playwright is NOT available in this container. Instead, you have two verified vector pipelines:
  - **Option 1 (Recommended — Scene-to-TikZ/SVG/PDF/PNG Compiler)**: Adapt the standalone `Drawing` scene pattern from `/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/VAR_COMM.tracka-swin-oma-flow-v1/experiments/tracka-swin-oma-flow-20261221/scripts/build_editable_figA0_architecture.py` (`scene.json` -> `tectonic --only-cached` (`/root/.liulu-isolated/home/.local/bin/tectonic`) -> `/root/.liulu-isolated/cache/uv/archive-v0/n-TekyK3yW_EXu1r/bin/python3` (`pymupdf`) editable `<text>` `fig.svg` + vector `fig.pdf` + 600-DPI `fig.png`). Note: if using `editable_svg()`, keep `len(patches) == len(gradients)` by only using `end != fill` gradients on axis-aligned `rect` items (use `end=None` on `poly`/`circle`). Run `/root/.liulu-isolated/home/.gemini/config/skills/tikz-diagrams/scripts/check_tikz_safety.py` and `check_tikz_visual.py --mode research --text-plot-overlap` to guarantee **0 text/line overlaps**, AND visually inspect `fig.png` using `read_file`!
  - **Option 2 (Vivid SVG Runtime + PyMuPDF)**: Use `source_asset.py` on `VA-003/diagram.svg` to produce `fig.svg`, then convert/inspect via `/root/.liulu-isolated/cache/uv/archive-v0/n-TekyK3yW_EXu1r/bin/python3` (`pymupdf`: `svg_doc.convert_to_pdf()` -> `fig.pdf` & `get_pixmap(dpi=600)` -> `fig.png`) and visually inspect `fig.png` via `read_file` until zero text overlap or clipping remains.
- Required outputs inside your assigned candidate directory (`A/` or `B/`):
  - `build_candidate.py` (reproducible generator script) + `scene.json` (if Option 1, so `figA0_native.py` can immediately export native editable `.pptx` and `.drawio` if your candidate is chosen!)
  - `fig.svg` (editable `<text>` elements), `fig.pdf` (1-page vector PDF), `fig.png` (high-DPI PNG)
  - `parts/index.json` + component SVG files in `parts/`
  - `README.md` (reproduction command, layout summary, font/scale check)
- Do NOT export `.pptx` yet during the A/B candidate phase, and do NOT touch any files outside your assigned `A/` or `B/` directory!
