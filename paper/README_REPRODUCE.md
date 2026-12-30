# Reproducing the IEEE Manuscript (`paper/main.pdf`) & Audited Experiments

## 1. Local LaTeX Compilation (Zero External Cloud Compilation)
This manuscript uses standard `IEEEtran` (`journal` class) + `IEEEtran` BibTeX style and compiles locally with `tectonic` (verified locally on `Tectonic 0.17.0` -> zero undefined references, zero undefined citations, zero overfull hboxes) or any standard `pdflatex` + `bibtex` TeXLive installation:

```bash
# Option A: Using tectonic
bash paper/build.sh

# Option B: Standard TeXLive pdflatex + bibtex
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## 2. Pure-CPU Reproduction of All Manuscript Figures, Tables & Protocol Tests (`0.0` GPU-min)
Every numerical claim in `paper/main.tex` (Sections I–VIII and Appendices A–C) traces directly to audited CSV/JSON/NPZ artifacts in `experiments/` and `rounds/`:

```bash
# Fig. 1 — Master 4-panel theory / ALOI blind confirmation / tested COIL-100 niche (R56)
python3 -I -B rounds/R56/paper/reproduce_paper_figures.py

# Fig. 2 — Archival R55 recomputation, w=0.34 reversal, concordance & policy map (R57-A1)
python3 -I -B experiments/R57-A1_archival_reverify/reverify_r55_and_common_w.py --bundle-path <PATH_TO_R54_FROZEN_BUNDLE_JSON>

# Fig. 3 — Non-turntable Google Objectron DEV synthesis (zero-shot reversal, R2A negative-K, common-w reversals, 2B Iso-1V; Blind test NOT_RUN)
python3 -I -B experiments/R58-M12_objectron_dev_lock/plot_r59_objectron_dev_figure.py

# R58/R59 Google Objectron 10-test protocol, direct bitmap-bit tamper, strict .pbdata parser, 3 custody counterexamples & R49 Gate-C immunity suite
python3 -I -B experiments/R58-M12_objectron_dev_lock/test_r58_protocol.py \
  --cache-root <LOCAL_CACHE_ROOT> --dino-ckpt <DINO_CKPT> --vggt-ckpt <VGGT_CKPT> --vggt-repo <VGGT_REPO>
```

## 3. Manuscript & Evidence Status Ledger (Rounds R57–R60)
- **R57**: Initial compilable 6-page IEEE draft, archival `R55` & `w=0.34` reversal verification (`R57-A1`), `Google Objectron (C-UDA-1.0)` qualification (`R57-M1`), and matched-parameter `2A/2B` capacity-matching design (`R57-M2`).
- **R58**: Complete 15-page compilable IEEE manuscript across `Sec. I`–`VIII` + frozen `Google Objectron` DEV bundle (`32` head weights, `5` external backbone artifacts, `120` interior temperatures, `360` exact $H=16$ bitmaps), bit-exact GPU rehearsal (`0.0` drift, `0.6958` GPU-min), and `R58-AUDIT-GO-v3/v4` certification.
- **R59 (Current)**: Complete manuscript with **Fig. 3** (`Objectron` DEV synthesis) and **Appendices A–C** (extended derivations, full `Objectron-Natural` & common-weight grids, `2B` machine-precision residuals, SHA-256 custody registry & reconciled GPU ledger). Honoring independent `xhigh` audit **`R58-AUDIT-GO-v6` (`NO-GO`)** on conservative full-wall failure billing (`27.7921` active + `34.8334` pre-`v1.4` idle-CUDA-context network aborts = `62.6255 / 60.0000` GPU-min), ALL GPU execution is halted and **`OBJECTRON-BLIND-EVAL` is transparently preserved as `NOT_RUN`** (`0/1` blind inferences consumed).
- **R60 (Next)**: Three parallel independent `xhigh` adversarial journal reviews (Theory, Experimental Fairness, Engineering Value), evidence-based manuscript revisions, final visually verified PDF compilation, and Chinese Advisor Final Delivery Report.
