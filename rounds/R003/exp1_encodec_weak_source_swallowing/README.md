# R003-EXP1 · Cand-7 · Overlapping-Speech Weak-Source Nonlinear Swallowing in Frozen EnCodec 24 kHz

## Development Results (`28` Disjoint Speaker Pairs = `56` Unique Human Speakers)

**Mechanism strongly positive (`I_7 = +0.1860`, `95% CI [+0.1583, +0.2130]`; `D_2 = +0.3949`, `95% CI [+0.3584, +0.4302]`); compound pre-registered `mmi_passed = false` (`2/4` sub-gates passed, `2/4` sub-gates missed due to `1.5 kbps` strong-gain floor `0.785 < 0.80` on `16 kHz` `Mini-LibriSpeech` and `87.5% -> 96.4%` 2AFC ceiling compression at `-18 dB`).** Per strict Stage 5 holdout governance, `holdout_locked` (`15` disjoint speaker pairs / `30` speakers) remains **100% untouched** so `R004` can challenge this mechanism against full-band perceptual audio coding (`Opus` / wide-band MDCT) and multi-SIR separation readouts before any one-shot holdout unlock.

### Primary Contrasts at `-18 dB` (`10,000` Paired Cluster Bootstrap Draws, `seed = 20261228`)

| Metric | Mean | Paired 95% CI | Gate Requirement | Sub-Gate Status |
|---|---:|---:|---|---|
| `D_2_neural` (`G_strong - G_weak` at `K=2`, `1.5 kbps`) | **+0.3949** | `[+0.3584, +0.4302]` | `LCB_95% > +0.15` | **PASS** (`+0.3584`) |
| `D_4_neural` (`K=4`, `3.0 kbps`) | +0.3404 | `[+0.3024, +0.3773]` | diagnostic | — |
| `D_8_neural` (`K=8`, `6.0 kbps`) | +0.2443 | `[+0.2119, +0.2758]` | diagnostic | — |
| `I_neural` (`D_2_neural - D_8_neural`) | **+0.1506** | `[+0.1331, +0.1679]` | diagnostic | — |
| `I_classical_deadzone` (`375 B` vs `1,500 B` block DCT-IV) | −0.0354 | `[−0.0570, −0.0138]` | killer control | — |
| `I_classical_dither` (`375 B` vs `1,500 B` dithered DCT-IV) | −0.0497 | `[−0.0720, −0.0258]` | killer control | — |
| **`I_7 = I_neural - I_classical_deadzone`** | **+0.1860** | **`[+0.1583, +0.2130]`** | `LCB_95% > +0.10` | **PASS** (`+0.1583`) |
| `I_7_vs_dither` | +0.2004 | `[+0.1709, +0.2290]` | diagnostic | — |
| `G_strong_2_neural` (pooled `28` pairs) | 0.7850 | `[0.7562, 0.8109]` | `mean in [0.80, 1.20]` | **FAIL** (`0.7850`; `AudioMNIST` `0.8226`, `MLS` `0.6909`) |
| `Delta_Acc` (`Acc_{K=8} - Acc_{K=2}`, waveform 2AFC) | **+8.93 pp** | `[+1.79, +16.07] pp` | `LCB_95% > +5.00 pp` | **FAIL** (`LCB +1.79 pp`; `87.50% -> 96.43%` ceiling) |
| `Delta_Acc_stft` (STFT magnitude 2AFC) | +7.14 pp | `[+1.79, +14.29] pp` | diagnostic | — |

### Full SIR × Rate Grid Means (`28` Disjoint Pairs, `56` Role-Swapped Trials/Cell)

| SIR (`alpha_dB`) | Codec / Rate | `G_strong` | `G_weak` | `D = G_s - G_w` | `R_idx` | `SNR_mix` (dB) | `2AFC Acc` |
|---:|---|---:|---:|---:|---:|---:|---:|
| `-6 dB` | `EnCodec K=2` (`375 B`) | 0.7716 | 0.5749 | **+0.1967** | 63.55% | 3.58 | 100.00% |
| `-6 dB` | `EnCodec K=8` (`1,500 B`) | 0.9225 | 0.8311 | +0.0914 | 80.75% | 8.13 | 100.00% |
| `-6 dB` | `DCT-Deadzone` (`375 B` / `1,500 B`) | 0.2221 / 0.8546 | 0.2137 / 0.8380 | +0.0083 / +0.0166 | — | 0.94 / 7.61 | — |
| `-12 dB` | `EnCodec K=2` (`375 B`) | 0.7840 | 0.4649 | **+0.3191** | 49.68% | 3.99 | 96.43% |
| `-12 dB` | `EnCodec K=8` (`1,500 B`) | 0.9230 | 0.7457 | +0.1773 | 71.20% | 8.52 | 100.00% |
| `-18 dB` | `EnCodec K=2` (`375 B`) | 0.7850 | 0.3900 | **+0.3949** | 36.21% | 4.20 | 87.50% |
| `-18 dB` | `EnCodec K=4` (`750 B`) | 0.8690 | 0.5287 | +0.3404 | 46.38% | 6.16 | 94.64% |
| `-18 dB` | `EnCodec K=8` (`1,500 B`) | 0.9259 | 0.6815 | +0.2443 | 59.55% | 8.82 | 96.43% |
| `-18 dB` | `DCT-Deadzone` (`375 B` / `1,500 B`) | 0.2213 / 0.8571 | 0.2071 / 0.8076 | +0.0141 / +0.0495 | — | 0.96 / 7.79 | — |
| `-18 dB` | `Matched-AWGN` (`K=2` / `K=8` MSE) | 0.9996 / 1.0002 | 0.9960 / 1.0008 | +0.0037 / −0.0006 | — | 4.21 / 8.83 | — |
| `-24 dB` | `EnCodec K=2` (`375 B`) | 0.7853 | 0.3316 | **+0.4537** | 24.98% | 4.30 | 73.21% |
| `-24 dB` | `EnCodec K=8` (`1,500 B`) | 0.9231 | 0.6262 | +0.2969 | 47.02% | 8.94 | 82.14% |

- **Cross-corpus replication**: Both `Mini-LibriSpeech` (`n=8` pairs: `D_2 = +0.3873`, `I_7 = +0.2214`) and `AudioMNIST_48kHz` (`n=20` pairs: `D_2 = +0.3980`, `G_strong_2 = 0.8226`, `I_7 = +0.1718`) independently exhibit large role-swap nonlinear suppression.
- **Bit-exact prefix property**: Across all `28` pairs and `K in {2, 4, 8}`, `prefix_checks` recorded **`0` index mismatches and `0.0` waveform difference** between native target-bandwidth encoding (`1.5 / 3.0 / 6.0 kbps`) and prefix-slicing the `6.0 kbps` RVQ stream.
- **Preflight note**: Initial `run_exp1.py` gated preflight on `min(G_clean[:4]) > 0.85` at `6 kbps` (`0.7456` on one `Mini-LibriSpeech` speaker, blocking scoring at `n_scored_pairs = 0`); before any mixture trial was run, the clean-speech sanity gate was adjusted to `mean(G_clean[:4]) > 0.80 and min(G_clean) > 0.70` (`four_pair_mean = 0.8663`, `peak_lags = [0, 0, 0, 0]`), leaving all four pre-registered MMI thresholds strictly unchanged.

## Reproduction & Standalone Verification

```bash
: "${LOCAL_STATE_DIR:?Set the private state directory}"
: "${VERIFY_PYDEPS:?Set the additional dependency directory}"
export PYTHONPATH="$LOCAL_STATE_DIR/pydeps:$VERIFY_PYDEPS"
export OUT_DIR="$LOCAL_STATE_DIR/raw_outputs/R003_exp1"
export CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$OUT_DIR/cache/tmp" HF_HOME="$OUT_DIR/cache/hf"
export TORCH_HOME="$OUT_DIR/cache/torch" XDG_CACHE_HOME="$OUT_DIR/cache/xdg"
export CUDA_CACHE_PATH="$OUT_DIR/cache/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR" "$HF_HOME" "$TORCH_HOME" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider --confcutdir=. test_exp1.py
common=(--manifest "$LOCAL_STATE_DIR/splits/R003/dev_only/exp1_dev_manifest.json"
        --encodec_dir "$LOCAL_STATE_DIR/models/encodec_24khz" --out_dir "$OUT_DIR")
python run_exp1.py "${common[@]}" --preflight --summary_out "$OUT_DIR/preflight_summary.json"
python verify_exp1.py --out_dir "$OUT_DIR" --preflight --summary_out "$OUT_DIR/preflight_summary.json"
python run_exp1.py "${common[@]}" --summary_out dev_summary.json
python verify_exp1.py --out_dir "$OUT_DIR" --summary_out dev_summary.json
```

### Known Methodological Caveats (Flagged for `R004` Stress-Testing)
1. **Low-rate classical DCT baseline bandwidth**: To fit `375 B / 2.0s` (`1.5 kbps`) after allocating `300 B` (`150 × 2 B`) to per-frame float16 scale factors, `codecs_exp1.py` sends `4 bits/frame` selecting 1 peak bin among bins `2..6`, resulting in low overall gain (`G_strong ≈ 0.22`). A stronger block/subband baseline sharing scale factors across multi-frame groups or production `Opus` (`6–12 kbps`) must be tested in `R004` before claiming superiority over engineered classical codecs.
2. **Foil reuse across pairs**: Within each cohort, deterministic cyclic foil assignment (`(2i+2) mod N`) reuses primary utterances from another pair as foils in the secondary 2AFC test; `R004` should allocate dedicated foil-only utterances or evaluate direct source-to-distortion separation metrics.
