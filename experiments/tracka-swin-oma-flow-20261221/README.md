# Track A: Swin-OMA-Flow

**Structured Multi-Amplitude Pilot Probing and Controllable Latent Refinement for Wireless Image JSCC Under RF Impairments**

## Directory Layout
- `FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md`: Comprehensive Chinese technical guide & 110/110 JSON-verified benchmark tables.
- `paper_ieee/`: IEEE double-column (`IEEEtran`) LaTeX manuscript (`swin_oma_flow_ieee_twc.tex`), verified BibTeX (`references.bib`), and compiled 11-page PDF (`swin_oma_flow_ieee_twc.pdf`).
- `src/`: Core neural codecs and protocol modules (`formal_common.py`, `oma_v2_models.py`).
- `scripts/`: End-to-end Stage-1A/1B training & 9-experiment evaluation (`run_phase12_train_and_eval.py`), IEEE figure generator (`generate_trackA_phase12_figures.py`), programmatic LaTeX builder (`build_ieee_latex_manuscript.py`), and verbatim table parity verifier (`verify_guide_numbers.py`).
- `results/`: Authoritative evaluation JSON (`results_trackA_phase3_complete.json`) and independent Codex Round-2/Round-3 audit reports.
- `figures/`: 600-DPI PNG and vector PDF publication figures (`figA1`–`figA6`) plus 3D PCA/LDA operator projection diagnostics.
- `checkpoints/`: Local gitignored directory backing up the 8 trained Phase-3 FP32 `.pt` checkpoints on PFS.
