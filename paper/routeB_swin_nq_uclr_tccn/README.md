# IEEE TCCN Manuscript Package — `Swin-NQ + 1-Step BLR + 45b Spatial-Variance Routing` (Route B)

**Title**: *Single-Checkpoint Prefix-Nested QAM for Digital Semantic Image Transmission With Soft Posterior Restoration and Spatial-Variance Subband Routing*

**Target Venue**: *IEEE Transactions on Cognitive Communications and Networking (IEEE TCCN)* (Submission Compliant: **13 double-column pages**, **< 200-word abstract**, **6 IEEE Index Terms**, **52 verified references**, **0 Overfull `\hbox`/`\vbox`**)

## Directory Layout

- `main_double.tex` / `main_double.pdf`: 13-page IEEE Transactions double-column manuscript (`\documentclass[10pt,journal,letterpaper]{IEEEtran}`).
- `main_single.tex` / `main_single.pdf`: Single-column draft review manuscript (`\documentclass[12pt,draftclsnofoot,onecolumn]{IEEEtran}`).
- `paper_body.tex`: Unified 8-section manuscript body shared by both entry points (`Lemma 1`, `Remark 1`, `Algorithm 1`, 7 double-column vector figures including `Fig. 1` system architecture, and 7 programmatic data tables).
- `references.bib`: 52 CrossRef/OpenAlex-verified BibTeX references (`IEEEtran.bst`).
- `derive_latex_tables.py`: Deterministic table generator reading `../../results/routeB_swin_nq_uclr_20261221/results_routeB_tccn_revision.json`, `results_routeB_tccn_supplement.json`, and `results_routeB_tccn_round2.json` into `tables/tab1_*.tex` .. `tables/tab7_*.tex` with consistency assertions.
- `figures/`: Vector PDF figures (`figB0_system_architecture` + `figB1` .. `figB8` + `figB5_receiver_ablations_unified`) exported by `../../experiments/routeB-swin-nq-uclr-20261221/scripts/generate_figB0_architecture.py` and `generate_routeB_clean_figures.py`.
- `STORY_CARD_zh.md`: Chinese narrative architecture, de-confounded `6,600`-step evidence map, and peer-review verification card.
- `EQUATION_AND_FIGURE_WALKTHROUGH_zh.md`: Equation-by-equation and figure-by-figure Chinese walkthrough synchronized with the revised 13-page manuscript.

## One-Command Reproduction

From this directory (`paper/routeB_swin_nq_uclr_tccn/`):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B derive_latex_tables.py
tectonic main_double.tex
tectonic main_single.tex
```
