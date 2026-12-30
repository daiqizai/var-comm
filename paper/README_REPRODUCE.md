# Reproducing the IEEE Manuscript (`paper/main.pdf`) & Audited Experiments

## 1. Local LaTeX Compilation (Zero External Cloud Compilation)
This manuscript uses standard `IEEEtran` (`journal` class) + `IEEEtran` BibTeX style and compiles locally with `tectonic` (verified locally on `Tectonic 0.17.0` -> 15-page double-column PDF, zero undefined references or citations) or any standard `pdflatex` + `bibtex` TeXLive installation:

```bash
# Option A: Using tectonic
bash paper/build.sh

# Option B: Standard TeXLive pdflatex + bibtex
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## 2. Pure-CPU Reproduction of Archival Figures, Tables & Protocol Tests (`0.0` GPU-min)
Every numerical claim in `paper/main.tex` traces directly to audited CSV/JSON/NPZ artifacts in `experiments/`:

```bash
# Master 4-panel theory / blind confirmation / tested niche figure (Fig. 1, R56)
python3 -I -B rounds/R56/paper/reproduce_paper_figures.py

# Archival R55 recomputation, w=0.34 reversal, concordance & policy map (Fig. 2, R57-A1)
python3 -I -B experiments/R57-A1_archival_reverify/reverify_r55_and_common_w.py --bundle-path <PATH_TO_R54_FROZEN_BUNDLE_JSON>

# R58 Google Objectron 10-test protocol, direct bitmap-bit tamper, strict .pbdata parser & R49 Gate-C immunity suite (0.0 GPU-min)
python3 -I -B experiments/R58-M12_objectron_dev_lock/test_r58_protocol.py \
  --cache-root <LOCAL_CACHE_ROOT> --dino-ckpt <DINO_CKPT> --vggt-ckpt <VGGT_CKPT> --vggt-repo <VGGT_REPO>
```

## 3. Manuscript Completion Status
- **R57**: Initial compilable 6-page IEEE draft (Abstract, Sec. I–III, verified `refs.bib`), archival `R55` & `w=0.34` reversal verification (`R57-A1`), `Google Objectron (C-UDA-1.0)` qualification (`R57-M1`), and matched-parameter `2A/2B` capacity-matching design (`R57-M2`).
- **R58 (Current — Pending Independent `R58-AUDIT-GO-v3` Certification & Plan-A Sync)**: Complete 15-page compilable IEEE manuscript across all core sections (`Sec. I`–`VIII`: full Theorems 1–3 & proofs, Related Work comparison matrix, `ALOI-BIFURC-CONFIRM` & `w=0.34` reversal, `Google Objectron` DEV findings & pre-registered joint protocol v1.2, tested `R44` interleaving/$\mathrm{RS}(3,1)$ baselines, archived `VAR` boundary, Limitations, Conclusion; `24` verified `refs.bib` entries) + frozen `Objectron` DEV bundle (`32` head weights, `5` external backbone artifacts, `120` interior temperatures, `360` exact $H=16$ bitmaps), GPU rehearsal (`0.0` drift), and 10-test protocol suite (`R58-AUDIT-GO` v1/v2 `NO-GO` findings remediated; awaiting `R58-AUDIT-GO-v3`).
- **R59–R60**: One-shot blind `Google Objectron` joint evaluation (`O1–O4`, `ZS1–ZS4`, `R2A/R2B`, Fig. 3), independent `xhigh` audit, Appendix, 3-angle adversarial manuscript review (Theory, Experimental Fairness, Engineering Value), final PDF compilation, and Chinese Advisor Decision Page.
