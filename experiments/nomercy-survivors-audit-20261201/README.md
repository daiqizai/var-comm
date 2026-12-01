# No-Mercy Baseline & Causal Falsification Audit (2026-12-01)

Independent falsification and survivor audit following `0b43215`:

- `probe_dir7a_nomercy.py`: Tests 32-port single-RF-chain `Blind-FAS` (`codex/dir7-fas-persist-impulse-v1`) against `best_of_6_measured` (exact no-Kriging 6-anchor switch), `same_arch_12pilot_krig`, `dedicated_7pilot_exact` (`41/48` payload), and `mismatch_cluster18deg` anisotropic scatterer mismatch on `common500` x 3 seeds (`1,500` frames/cond).
- `probe_dir6b_nomercy.py`: Single-factor causal decomposition of ultra-low-rate `BayesVAR-d16` (`codex/dir6-matched-breakthroughs-v1`, `384` & `768` wireless symbols) from identical `f_coarse` (`proposed`, `pure_discrete_w1`, `free_halluc_tau0`, `nearest_vq_novar`, `ar_off`, and `oracle_swin_genie_perc`).
- `probe_nest_realframe_nomercy.py`: Evaluates zero-extra-bit online Bayesian persistence/changepoint LP (`online_bocpd_persist_lp`) on the complete `120,000` real `1,024`-symbol LDPC+CRC+Arithmetic `NeST` physical frame matrix (`nestcom_unified_calibration_20261103_v1`, `582038a` 50/50 split) against `fixed_minimax_robust_lp`, `throughput_minimax_lp`, `conventional_backoff_amc`, `fixed_slow_lp`, and `static_safe_lp`.

Full numerical summaries and reports are in `../../reports/nomercy_survivors_20261201/`.
