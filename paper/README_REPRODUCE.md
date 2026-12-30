# Reproducing the IEEE Manuscript (`paper/main.pdf`) & Archival Verification Figures

## 1. Local LaTeX Compilation (Zero External Cloud Compilation)
This manuscript uses standard `IEEEtran` (`journal` class) + `IEEEtran` BibTeX style and compiles locally with `tectonic` (or any standard `pdflatex` + `bibtex` TeXLive installation):

```bash
# Option A: Using tectonic (verified locally on Tectonic 0.17.0)
bash paper/build.sh

# Option B: Standard TeXLive pdflatex + bibtex
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## 2. Pure-CPU Reproduction of Archival Figures & Tables (`0.0` GPU-min)
Every numerical claim in `paper/main.tex` traces directly to archived audited CSV/JSON/NPZ outputs in `experiments/`:

```bash
# Master 4-panel theory / blind confirmation / tested niche figure (R56)
python3 -I -B rounds/R56/paper/reproduce_paper_figures.py

# Archival R55 recomputation, w=0.34 common-weight reversal, concordance & policy map (R57-A1)
python3 -I -B experiments/R57-A1_archival_reverify/reverify_r55_and_common_w.py --bundle-path <PATH_TO_FROZEN_BUNDLE_JSON>
```

## 3. Manuscript Completion Schedule
- **R57 (Current)**: Abstract, Sec. I (Introduction & 3-Layer Attribution), Sec. II (System Model & Correlated 3-Packet Erasure Protocol), Sec. III (Neural Receivers, Frozen Protocol & Reinforcement Designs), Sec. IV (Blueprint & Archived VAR Boundary), `refs.bib` (`23` verified bibliography entries; `18` cited in the R57 draft), compiled `paper/main.pdf`.
- **R58**: Full Theorems 1–3 & Proofs, Related Work comparison table, ALOI Blind Confirmation & Weight-Regime Reversal Section, plus `Google Objectron` (`C-UDA-1.0`) DEV qualification, capacity-matching training/selection, and independent `GO` lock.
- **R59–R60**: One-shot blind `Google Objectron` Reinforcement 1 + 2 evaluation, independent `xhigh` audit, complete Results/Limitations/Conclusion/Appendix, 3-angle adversarial manuscript review (Theory, Experimental Fairness, Engineering Value), final PDF compilation, and Chinese Advisor Decision Page.
