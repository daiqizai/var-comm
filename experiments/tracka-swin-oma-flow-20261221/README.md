# Track A: Swin-OMA-Flow

**Structured Multi-Amplitude Pilot Probing and Controllable Latent Refinement for Wireless Image JSCC Under RF Impairments**

## Live Repository Structure
- `src/`: Core neural codecs and physical protocol modules (`formal_common.py`, `oma_v2_models.py`).
- `configs/`: Calibrated 5G NR LDPC MCS SINR thresholds (`nr5g_mcs_thresholds.json`).
- `scripts/`:
  - `run_phase12_train_and_eval.py`: End-to-end Stage-1A/1B meta-training, smoke verification, and 9-experiment evaluation (`--stage smoke | train_baselines | train_ours | train_all | eval_all | update_diag_a9`).
  - `generate_trackA_phase12_figures.py`: Programmatic IEEE double-column (`7.14 in`) `figures4papers` figure suite (`figA1`–`figA6` in 600-DPI PNG and vector PDF).
  - `build_ieee_latex_manuscript.py`: Programmatic `IEEEtran` LaTeX manuscript generator from `results/results_trackA_phase3_complete.json`.
  - `build_verified_guide_tables.py` & `verify_guide_numbers.py`: Verbatim 110-row Markdown table generator and parity auditor.
  - `run_tracka_pipeline.sh`: One-command live verification, figure generation, LaTeX PDF compilation, and pytest execution.
- `tests/test_tracka_swin_oma_flow.py`: Repository-native path hygiene, CAZAC/interleaving bijection, and JSON/guide parity unit tests.
- `results/`: Authoritative evaluation JSON (`results_trackA_phase3_complete.json`) and independent audit logs.
- `figures/`: Publication figures (`figA1`–`figA6` PNG & vector PDF).
- `paper_ieee/`: `IEEEtran` LaTeX source (`swin_oma_flow_ieee_twc.tex`), bibliography (`references.bib`), and compiled 11-page PDF (`swin_oma_flow_ieee_twc.pdf`).
- `FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md`: Comprehensive Chinese technical documentation.
- `checkpoints/` & `cache/`: Local gitignored PFS directories holding the 8 trained FP32 `.pt` model checkpoints and dataset/BPG caches for instant in-place execution.

## Quick Verification & Build
```bash
cd experiments/tracka-swin-oma-flow-20261221
bash scripts/run_tracka_pipeline.sh
```
