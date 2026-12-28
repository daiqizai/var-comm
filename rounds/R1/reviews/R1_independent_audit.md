# R1-AUDIT — Independent Phase-4 audit

**Verdict: 0/4 experiments passed their complete Phase-4 gates. Do not launch Phase-5 holdout confirmation.** The decision is warranted. The audit identified two minor reporting errors, several experimental limitations, and scientifically useful narrower findings.

I independently executed CPU-only Python calculations using the specified frozen interpreter and `TMPDIR`. I did not import or execute the experiment runners, modify files, launch GPU jobs, open either protected test file, or generate confirmation scenes.

## 1. Independent numerical recomputation

All paths below are relative to the supplied worktree. Each experiment's `summary.json`, `sanity_check.json`, `run_experiment.py`, `REPORT.md` and supporting implementation files were inspected alongside its CSV.

| Experiment and raw CSV | Rows | Independent units | `max_abs_diff` vs JSON | `max_abs_diff` vs printed report |
|---|---:|---|---:|---:|
| `experiments/R1-P4_cosurvival/per_doc_results.csv` | 47,544 | 48 FUNSD + 52 CORD | `8.881784197001252e-16` | `0.004994553630087495` |
| `experiments/R1-P3_prior_evidence/per_template_results.csv` | 7,200 | 60 fit + 60 validation | `1.3322676295501878e-15` | `0.0037019038706054275` |
| `experiments/R1-P6_active_verif/per_receipt_results.csv` | 3,420 | 97 real + 93 paired breaks | `5.1958437552457326e-14` | `0.003711340206185021` |
| `experiments/R1-P1_rdp_factuality/per_doc_results.csv` | 13,176 | 100 CORD + 149 FUNSD | `4.440892098500626e-14` | `0.04952123903820649` |

JSON differences use native metric units. Report differences use each cell's displayed units, including percentages and percentage points, before rounding. I independently reconstructed headline estimates and paired bootstrap intervals using 2,000 resamples.

**All four CSV-derived JSON comparisons meet `1e-12`.** All four CSV SHA-256 digests match their sanity records.

### Reporting discrepancies

Two P3 ECE entries exceed their displayed rounding tolerance.

| `R1-P3_prior_evidence/REPORT.md` | Printed | Independently calculated | Correct 5-decimal value |
|---|---:|---:|---:|
| Line 43, SD temperature ECE | .01494 | .01493456411404072 | **.01493** |
| Line 45, MLP evidence-only ECE | .07265 | .07264476147116634 | **.07264** |

The JSON contains the correct values. Neither discrepancy affects a gate.

No unexplained missing CSV rows, duplicate experiment keys, or headline denominator mismatches were found.

## 2. Command, holdout and information-flow audit

| Experiment | Recorded execution and supporting evidence | Assessment |
|---|---|---|
| P4 | `--split dev`, `runtime.json`, `cord_split.json`, `funsd_dev_split.json`, `visual.py:123–137` | FUNSD train and CORD validation only. Confirmation requires separate authorization. |
| P3 | Default development execution, `measure.py:23`, `gpu.log`, `stats.log`, `raw.npz` | Exact seeds 1000–1059 and 2000–2059. `confirm_executed=false`. No confirmation seeds in measurements or CSV. |
| P6 | `--split validation`, `run_experiment.py:535–585`, `sanity_check.json` | Validation input only. File-access allowlist and authorization guard present. |
| P1 | Default execution without `--confirm`, `run_experiment.py:46–79` | Recorded inputs exclusively CORD validation and FUNSD train. Zero blocked attempts. |

**No evidence of protected holdout access.** References to test filenames and confirmation seed ranges occur in guarded branches or overlap assertions. P3 and P1 rely on the confirmation CLI flag, whereas P4 and P6 additionally require authorization environment variables.

The available artifacts establish consistency with development-only execution. They do not constitute a complete historical operating-system access log.

### Leakage, budgets and independent units

| Experiment | Information flow and budget | Aggregation and caveats |
|---|---|---|
| P4 | Adaptive placement receives only public `q`. Realized masks are confined to evaluation and the labeled oracle. Every CSV row satisfies `TX=4R`, `RX=2R`. | Document-weighted bootstrap. FUNSD form 42 has no eligible evaluation episode. CORD retains 52/100 eligible receipts. |
| P3 | Calibration, channel scaling and sender response models use fit templates. Oracle likelihood columns are excluded from decisions. Independent reconstruction produced zero mismatched adaptive actions. | Receiver bootstrap uses 60 templates. Sender bootstrap uses 30 complete dyads and 1,080 eligible validation trials per receiver. **The explicit bit lacks demonstrated physical rate equivalence.** |
| P6 | Query choices use posterior risk and crossover. All independently reconstructed query selections matched. Interactive overhead is `ceil(log₂M)+1`, matched by forward parity bits. | Receipt-level bootstrap. IDs 41, 59, 60 excluded by field count. Shared candidate lists, reliable feedback and simulated OCR are assumptions. |
| P1 | Nested fitting and calibration exclude evaluation documents. Reconstructed quotas match training-fold prevalence. Additional context bits are charged. | Paired document bootstrap with shared attribute weights. Fine at R=2 costs 4 bits. Joint at R=2/4 costs 7 bits. |

**Independence caveat.** I matched the permitted CORD validation input against its recorded hash and found identical parsed annotations for receipts **16 and 38**, although their boxes and image IDs differ. P1 groups them in fold 2. P6 assigns them to folds 0 and 3. Both bootstrap by document ID.

Removing either receipt from the existing P6 predictions changes its integrated gain from 0.247964% to 0.250099% or 0.248909%. P1 still has at most two qualifying attributes. This potential dependence does not overturn either verdict.

---

## 3. Failure-case inspection

### R1-P4 — Co-survival

**FAIL.** No rate meets the simultaneous 25% reversal, +5 pp over fixed and +3 pp over MDS requirements.

| Benchmark | Best adaptive gain over MDS | Highest-rate adaptive | Highest-rate MDS |
|---|---:|---:|---:|
| FUNSD visual | +0.059248 pp | 48.169595% | 49.019188% |
| FUNSD layout | −3.458405 pp | 60.793248% | 73.706749% |
| CORD | +0.171288 pp | 47.918763% | 50.196668% |

Concrete horizontal, channel-pooled CSV examples:

| Document | Rate | Input | Adaptive | MDS |
|---|---:|---|---:|---:|
| 96 | 64 | Visual | 46.0198% | 47.3532% |
| 96 | 64 | Layout | 63.4209% | 76.8378% |
| 102 | 64 | Layout | 65.6827% | 83.4192% |
| valid-21 | 32 | CORD | 52.9279% | 47.4729% |

Document 96 illustrates the reversal artifact. Visual-only \(D_H=-0.088450\), \(D_V=+0.045952\), despite weak recovery. With layout, both contrasts become strongly positive.

The evaluation algebra in `protocol.py` permits reversals through decoder bias. Binding reversal is algebraically guaranteed under label exchange. Additionally, the FUNSD target links themselves are defined geometrically.

**Valid narrowed claim.** Layout provides substantial predictive signal for this heuristic matching task, and half-rate MDS exploits it better across every tested rate. The recorded distance control reduces the layout probability gap from 48.32 to 8.08 pp. Semantic complementarity remains unestablished.

Evidence: `experiments/R1-P4_cosurvival/{protocol.py,coding.py,statistics_p4.py,distance_control.json,REPORT.md:23–75}`.

### R1-P3 — Prior versus evidence

**FAIL for frozen SD1.5 and the full sender mechanism.** The learned control retains a genuine, narrower calibration result.

| Receiver | Temperature NLL | Separate NLL | Relative reduction [95% CI] |
|---|---:|---:|---:|
| SD1.5 factual | .695720932 | .695842107 | −0.017417% [−0.030829, −0.004471] |
| MLP factual | .622949510 | .547086236 | **12.178078% [1.396298, 20.870708]** |
| SD1.5 response | .692730463 | .692728497 | +0.000284% |
| MLP response | .367923954 | .367893927 | +0.008161% |

All SD raw and pure-noise scores reconstructed from the 16 paired per-step SSE columns with **exact difference 0**.

High-strength neutral validation examples, showing calibrated evidence from fact 0 to fact 1:

| Seed | Domain | SD1.5 | MLP |
|---|---|---|---|
| 2000 | Left/right | −.092388 → −.104337 | −1.309972 → +.490425 |
| 2003 | Day/night | +.156475 → +.058238 | −3.173005 → +3.113978 |
| 2005 | 30/60 | +.004937 → +.008072 | −.152919 → −.281453 |

Seed 2000 also illustrates the calibration benefit. For fact 1 under strongly conflicting context, the MLP temperature logit is −0.815351, while separate calibration gives +0.489284.

#### Is SD1.5 intrinsically weak?

**The experiment cannot establish that conclusion.**

- Independently calculated channel strengths were **1.503492, 3.006984, 5.011639**, matching the design.
- SD1.5 correctly ordered only **25/60, 27/60, 25/60** neutral counterfactual pairs.
- A separate fit-only matched projection I calculated from `raw.npz` correctly ordered **59/60 at every strength**, reproducing the control's ordering without using its network.
- SD prompts produced only **13/24** intended prior signs and **0/6** ordered domain ladders. The MLP achieved 24/24 and 6/6.
- The actual latent mixing coefficient spans only **0.000613–0.017437**. `measure.py` then applies additional diffusion noise to the already noisy observation.

The channel contains recoverable information, but the frozen denoising proxy fails to extract it reliably. Rendering, prompt suitability, effective SNR and the denoising readout remain confounded. The eight-step unweighted SSE contrast is also an approximate score rather than an exact ELBO likelihood.

The MLP's evidence-only NLL is .547086262, within **2.61×10⁻⁸** of the separate model. Its factual advantage largely comes from suppressing a contextual prior rendered irrelevant by balanced evaluation.

Sender gains versus temperature were 0% for SD and +0.144648% for MLP. The MLP accuracy peak remained in bin 2 at every strength and disappeared under log-loss.

**Valid narrowed claim.** Separate calibration can remove misleading contextual bias in this learned, balanced binary control. Neither frozen-receiver identification nor a moving sender optimum is demonstrated.

Evidence: `experiments/R1-P3_prior_evidence/{measure.py,control.py,sender.py,statistics_p3.py,raw.npz,REPORT.md:11–83}`.

### R1-P6 — Active verification

**FAIL.** Soft reversal frequency is **4/97 = 4.123711%** [1.030928%, 8.247423%]. Hard arithmetic produces **0/97**.

The independently integrated soft posterior risks are:

| Fixed | Aware | Forward FEC | Aware reduction |
|---:|---:|---:|---:|
| .49310546 | .49188273 | .46130997 | **0.247964% [0.005072, 0.636898]** |

The fixed comparator's alternative marginal-uncertainty tie-break reduces the gain to **0.040346%**.

All four reversals began with two tied zero-noise optima.

| Receipt | Crossover | Fixed → aware | Posterior improvement | Annotated improvement |
|---|---:|---|---:|---:|
| 97 | .25 | total → cash | .079755 | +.25 |
| 21 | .25 | menu[0] → menu[3] | .029141 | +.25 |
| 99 | .20 | cash → menu[0] | .108473 | **−.20** |
| 73 | .25 | cash → change | .012852 | **−.75** |

Only receipt 99 beats every original tied optimum by more than .01 fields. Its initial factual decode was already correct.

**Receipt 40 counterfactual independently verified.** I enumerated its 256 binary assignments directly from the CSV. Changing total from 379,500 to 329,500 causes a correct hub reply to change tax from 34,500 to 3,450. Propagation probability is 100% at zero noise and 80% at \(e=.20\).

Across the 93 controlled breaks, integrated hub propagation reaches **5.351613%**, versus **0.210%** across real receipts. This demonstrates susceptibility to dependency misspecification. The sole natural B receipt cannot establish population prevalence.

**Verification caveat.** The literal ten-draw Monte Carlo check fails the .01 tolerance at **.03828301**. Ten streams with 4,096 draws each reduce the maximum discrepancy to **.00105482**. The report discloses this correctly.

Evidence: `experiments/R1-P6_active_verif/run_experiment.py:123–187,330–421,441–506` and `REPORT.md:9–80`.

### R1-P1 — Contextual factual allocation

**FAIL for the three-attribute survival gate.** The result is mixed, with meaningful target-specific benefits.

| Base rate | Fine cost | Qualifying attributes | Macro reduction |
|---:|---:|---:|---:|
| 2 | 4 | 2/5, over budget | 15.932188% |
| 4 | 4 | 2/5 | 12.635466% |
| 8 | 8 | 1/5 | 10.743089% |
| 16 | 16 | 1/5 | 13.056813% |

At four bits, Service gains **36.355240%**, Card **28.315281%**, and Discount loses **4.616775%**.

Actual positive-target CSV rows at R=4:

| Receipt | Target | PS probability | Fine allocation | Error saved |
|---|---|---:|---:|---:|
| 45 | Service | .459986 | .833333 | +.373347 |
| 55 | Card | .477839 | 1.000000 | +.522161 |
| 7 | Discount | .068757 | 0 | −.068757 |

Receipt 7's fit-cell quota is zero. Allocation necessarily deletes this real positive. Discount has only six positives, and five bootstrap samples have undefined FNR. These omissions are recorded.

**The strongest theoretical result survives.** I independently enumerated all 126 controlled cells using exact rational arithmetic. The largest difference from stored percentage gains was `2.5622171051509213e-11` percentage points, attributable to floating-point cancellation. The controlled arm is separate from the empirical CSV.

For the equal-variance example:

| Posterior law | Within-context variance | Optimal gain |
|---|---:|---:|
| Binary soft refinement, \(d=.9\) | .106787109375 | 47.368421% |
| Erasure, reveal probability .81 | .106787109375 | 0% |

Residual variance alone cannot determine optimal allocation improvement. The posterior upper-tail structure matters. Joint-context empirical gains of 0.18% and 1.30% are descriptive collapse signals, with intervals extending above 5%.

Evidence: `experiments/R1-P1_rdp_factuality/run_experiment.py:168–270,305–411,490–554` and `REPORT.md:5–27,96–123`.

---

## 4. Final verdict calibration

| Proposal | Phase-4 verdict | Defensible scientific contribution |
|---|---|---|
| R1-P4 | **FAIL** | Geometry dependence and equal-budget MDS dominance on layout |
| R1-P3 | **FAIL** | Learned-control calibration benefit and scoring-rule sensitivity |
| R1-P6 | **FAIL** | Tie-sensitive query value and controlled dependency-error propagation |
| R1-P1 | **FAIL** | Exact allocation boundary, equal-variance counterexample and target-specific gains |

**Recommendation: preserve all three confirmation resources untouched.** No complete proposal qualifies for Phase 5 under its existing gates. P1's theoretical counterexample and P6's controlled propagation result deserve preservation as independent findings. P3 warrants a redesigned development-only measurement study before any broader claim about diffusion receivers.

The numerical audit supports the original stop decision. It does not support interpreting all four failed gates as universal scientific impossibility results.

**Audit status:** completed read-only, CPU-only. No repository changes, training, confirmation execution, commit or push.