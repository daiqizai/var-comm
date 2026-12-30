# Reproducing the IEEE Manuscript (`paper/main.pdf`) & Audited Experiments

## 1. Local LaTeX Compilation (Zero External Cloud Compilation)
This manuscript uses standard `IEEEtran` (`journal` class) + `IEEEtran` BibTeX style and compiles locally with `Tectonic 0.17.0` (verified locally with zero undefined references, zero undefined citations, and zero overfull hboxes) or any standard TeXLive `pdflatex` + `bibtex` installation:

```bash
# Option A: Using tectonic (script assumes tectonic is installed locally)
bash paper/build.sh

# Option B: Standard TeXLive pdflatex + bibtex
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## 2. Public Pure-CPU Numerical Replay & Figure Reproduction (`0.0` GPU-min, Zero Private Artifacts)
**Python dependencies**: Python `>= 3.10` with `numpy`, `matplotlib`, and `scipy` (verified on the isolated `frozen_visual_py310` environment; bare system `python3` without `numpy`/`matplotlib` will require activating an environment containing those packages).

```bash
# 1. Public zero-private-artifact replay of 300 gross ALOI contrasts, 200 blind Objectron midpoint arrays (20,000 vals), R58 DEV, R44 Table VII & R61 receipt
python3 -I -B paper/reproduce_public_tables.py

# 2. Fig. 1 — Master 4-panel theory / ALOI blind confirmation / tested COIL-100 niche (writes rounds/R56/paper/; copy PDF to paper/figures/)
python3 -I -B rounds/R56/paper/reproduce_paper_figures.py
cp rounds/R56/paper/fig_R56_paper_summary.pdf paper/figures/

# 3. Fig. 3 — Completed one-shot blind Google Objectron synthesis (writes both experiment dir and paper/figures/)
python3 -I -B experiments/R58-M12_objectron_dev_lock/plot_r61_objectron_blind_figure.py
```

## 3. Private-Artifact Custody & Bit-Exact Tamper Verification (Requires Local Private Cache)
Reproducing Fig. 2 from raw serialized decision bitmaps or running the full 10-test cryptographic custody/tamper suite requires locally retained private files (frozen JSON bundles, trained `.pt` head weights, backbone checkpoints, historical attempt lock files, partial Stage-2 JPEG cache, and DEV `.pbdata` sample) excluded from GitHub by Plan-A sanitization:

```bash
# Fig. 2 — Archival R55 recomputation, w=0.34 reversal & policy map (writes experiments/R57-A1_archival_reverify/; copy PDF to paper/figures/)
python3 -I -B experiments/R57-A1_archival_reverify/reverify_r55_and_common_w.py --bundle-path <PATH_TO_R54_FROZEN_BUNDLE_JSON>
cp experiments/R57-A1_archival_reverify/fig_R57_weight_regime_policy_map.pdf paper/figures/

# R58/R59 10-test cryptographic tamper, strict .pbdata parser, 3 custody counterexamples & R49 Gate-C immunity suite
python3 -I -B experiments/R58-M12_objectron_dev_lock/test_r58_protocol.py \
  --cache-root <LOCAL_CACHE_ROOT> --dino-ckpt <DINO_CKPT> --vggt-ckpt <VGGT_CKPT> --vggt-repo <VGGT_REPO>
```

## 4. Manuscript & Independent Review Ledger (Rounds R57–R61)
- **R57–R58**: Compilable IEEE manuscript draft (`Sec. I`–`VIII`), archival `R55` & `w=0.34` reversal verification (`R57-A1`), `Google Objectron (C-UDA-1.0)` DEV freeze (`32` heads, `5` backbones, `120` temperature slots = `108` interior + `12` shared fixed-$f_1$, `360` policy entries), bit-exact GPU rehearsal (`0.0` drift, `0.6958` GPU-min), and `R58-AUDIT-GO-v3/v4`.
- **R59–R60**: Honoring independent `xhigh` audit `R58-AUDIT-GO-v6` (`NO-GO`) on conservative full-wall failure billing (`62.6255 / 60.0000` GPU-min under `C-R53-VERIFY-01`), all GPU execution halted (`OBJECTRON-BLIND-EVAL` preserved `NOT_RUN`), 3 parallel independent `xhigh` journal reviews (`rounds/R60/reviews/review_{theory,fairness,engineering}_codex.md`) were resolved, and `paper/reproduce_public_tables.py` was built.
- **R61 (Completed Blind Objectron Confirmation & Final Manuscript Update, `1.0757 / 2.0000` GPU-min under `C-R61-OBJ-BLIND-01`)**: Following explicit user Option-2 supplementary authorization (`C-R61-OBJ-BLIND-01`, `+2.0000` A800 GPU-min), `v1.6` passed `11/11` CPU tests, independent `R61-AUDIT-GO-v7` (`GO`, `0` P0/`0` P1), and Plan-A lock sync (`6fb04d41...`), then completed the single locked `OBJECTRON-BLIND-EVAL` blind evaluation (`100/100` unseen official `test` sequences, `1.0757` GPU-min, peak `1.80 GiB`). Independent read-only post-blind forensic audit **`R61-AUDIT-BLIND`** (`PASS_WITH_AMENDMENTS`, `0.0` replay error across `200` midpoint arrays and `5,398` summary fields) verified `4/4` primary `Holm-4` confirmation (`O1–O4`), `3/4` secondary zero-shot reversals (`ZS2` unconfirmed), the `O4` curvature-polarity transfer-failure decomposition (`48.45%` from `MVOnly` `-5.501 mnat`), out-of-sample negative curvature on `DINOv2-B` (`-1.1785 [-2.154, -0.186] nat`), common-weight `w=0.30` reversal (`-11.756 mnat`), and blind `2B` Theorem 2 consistency (`<= 3.30e-17`). Updated manuscript, Fig. 3, Appendices B–C, `paper/reproduce_public_tables.py` (`5/5` PASS), and `rounds/R61/summary/ADVISOR_FINAL_DELIVERY_R61_zh.md`.
