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
# 1. Public zero-private-artifact replay of 300 gross ALOI contrasts, R55/R58 tables, R44 Table VI & R59 NOT_RUN custody
python3 -I -B paper/reproduce_public_tables.py

# 2. Fig. 1 — Master 4-panel theory / ALOI blind confirmation / tested COIL-100 niche (writes rounds/R56/paper/; copy PDF to paper/figures/)
python3 -I -B rounds/R56/paper/reproduce_paper_figures.py
cp rounds/R56/paper/fig_R56_paper_summary.pdf paper/figures/

# 3. Fig. 3 — Non-turntable Google Objectron DEV synthesis (writes both experiment dir and paper/figures/)
python3 -I -B experiments/R58-M12_objectron_dev_lock/plot_r59_objectron_dev_figure.py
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

## 4. Manuscript & Independent Review Ledger (Rounds R57–R60)
- **R57–R58**: Compilable IEEE manuscript draft (`Sec. I`–`VIII`), archival `R55` & `w=0.34` reversal verification (`R57-A1`), `Google Objectron (C-UDA-1.0)` DEV freeze (`32` heads, `5` backbones, `120` temperature slots = `108` interior + `12` shared fixed-$f_1$, `360` policy entries), bit-exact GPU rehearsal (`0.0` drift, `0.6958` GPU-min), and `R58-AUDIT-GO-v3/v4`.
- **R59**: Honoring independent `xhigh` audit **`R58-AUDIT-GO-v6` (`NO-GO`)** on conservative full-wall failure billing (`27.7921` billed subtotal + `34.8334` pre-`v1.4` idle-CUDA-context network aborts = `62.6255 / 60.0000` GPU-min), all GPU execution halted and **`OBJECTRON-BLIND-EVAL` preserved as `NOT_RUN`** (`0/1` blind inferences consumed). Added Fig. 3 and Appendices A–C.
- **R60 (Final Stage Delivery, `0.0` GPU-min)**: Completed **3 parallel independent read-only `xhigh` adversarial journal reviews** (`rounds/R60/reviews/review_{theory,fairness,engineering}_codex.md`), resolved all P0/P1/P2 findings on verified evidence (Appendix A outage normalization & lattice-cell-density proof, finite-horizon operational band, Table III/IV/VI/VIII/X corrections, exploratory fixed-$c_{\mathrm{aux}}$ sensitivity, `RS(3,2)+B` & `Causal_HMM_opt` baselines, `UNMATCHED_SENSITIVITY_ARM` & `StateAware(dev)` calibration, `paper/reproduce_public_tables.py`), compiled final zero-warning `paper/main.pdf`, and delivered `rounds/R60/summary/ADVISOR_FINAL_DELIVERY_zh.md`.
