# Separately Attributed Forensic Audit Amendment — `R45-V1`

- **Amendment Date**: `2026-12-29`
- **Superseding Source**: Independent Hostile Audit [R45_audit_codex.md](../../rounds/R45/reviews/R45_audit_codex.md) (`gpt-6.3-astra --effort xhigh`)
- **Binding Verdict**: **`PASS_WITH_AMENDMENTS`** (All `32` aggregate means, paired contrasts, transition counts, exact McNemar p-values, and sorted-ID `PCG64(4502)` 10,000-draw CIs independently reproduced!)

## Mandatory Corrections Applied & Disclosed
1. **Masking Count Error Corrected (`10/14`, NOT `11/14`)**: Among the `14` images where `Clean_GT → GT_s1to6_AR_7to10` flipped `YN_pair` from `1` to `0`, **`10/14` (`71.43%`)** remained correct under 4-way `MCQ` and **`4/14`** (`533206`, `180487`, `210032`, `179642`) failed `MCQ` (original `REPORT.md` line 36 miscounted `180487`, which was `mcq: 0 → 0`, as masked). Fixed in `R45_lit_var_soft_rx.md`, `plot_r45_figure.py`, and `R45_summary_zh.md`.
2. **Methodological Scope & Comparability**:
   - `run_r45_v1.py` used center square crop + PIL bilinear resize and full-image prompts, differing from `R25-P1`'s bicubic shorter-side resize + cropped-object prompts; results are internally paired across the 4 R45 arms, NOT directly comparable to R25 raw accuracies. (Stale docstring mention of `FIT+DEV=80` noted; execution strictly used `64` DEV images.)
   - Bootstrap intervals depend on sorted `image_id` ordering (`PCG64 seed=4502`, 10,000 draws).
   - `Qwen2-VL-2B` ran in `bfloat16` yielding `3` exact `P(Yes)=0.5` ties (`426329 Clean`, `356248 Full VQ`, `325838 S6+AR`); strict `>0.5` preserves the core `S6−Clean` collapse (`2/14, p=0.00418`) while weakening `S6−S5` (`9/3, p=0.1460` vs `10/3, p=0.0923`).
   - Evaluated ONLY category & single-distractor binary presence under one frozen reader (`Qwen2-VL-2B`) with null-class greedy `VAR-d16` continuation — NOT fine-grained attributes/counts, NOT formal equivalence of `VQ_Full10` (lossy codec, `LPIPS=0.1073`, `YN_pair` CI allows `-9.38 pp`), and NOT guaranteed `80%` power at `N=128` (illustrative plug-in exact McNemar power at `N=128` is `74.96%` for `YN_pair`, `85.27%` for `MCQ`).
   - Future 432-channel-use short-code baselines must explicitly specify information-bit payload reduction/rate below 432 bits (cannot carry 432 unconstrained info bits + parity inside 432 BPSK uses).
