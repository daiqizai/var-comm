# IEEE TCCN Manuscript Package — `Swin-NQ + UCLR + SC-PBA` (Route B)

**Title**: *Prefix-Nested QAM for Digital Semantic Image Transmission With Uncertainty-Aware Latent Refinement and Semantic Subband Routing*

**Target Venue**: *IEEE Transactions on Cognitive Communications and Networking (IEEE TCCN)* (Initial-Submission Compliant: **13 double-column pages**, **< 200-word abstract**, **5 IEEE Index Terms**)

## Directory Layout

- `main_double.tex` / `main_double.pdf`: 13-page IEEE Transactions double-column initial-submission manuscript (`\documentclass[journal]{IEEEtran}`).
- `main_single.tex` / `main_single.pdf`: Single-column draft review manuscript (`\documentclass[12pt,draftclsnofoot,onecolumn]{IEEEtran}`).
- `paper_body.tex`: Unified 8-section manuscript body shared by both entry points (`Proposition 1`, `Theorem 1`, `Algorithm 1`, 8 vector figures, and 6 programmatic data tables).
- `references.bib`: 28 author- and DOI-verified BibTeX references (`IEEEtran.bst`).
- `derive_latex_tables.py`: Deterministic table generator reading `../../results/routeB_swin_nq_uclr_20261221/results_routeB_clean_master.json` into `tables/tab1_*.tex` .. `tables/tab6_*.tex` with consistency assertions.
- `figures/`: Vector PDF figures (`figB1` .. `figB8`) exported by `../../experiments/routeB-swin-nq-uclr-20261221/scripts/generate_routeB_clean_figures.py`.
- `STORY_CARD_zh.md`: Chinese narrative architecture, evidence map, and Codex pre-submission audit calibration guide.

## One-Command Reproduction

From this directory (`paper/routeB_swin_nq_uclr_tccn/`):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B derive_latex_tables.py
tectonic main_double.tex
tectonic main_single.tex
```
