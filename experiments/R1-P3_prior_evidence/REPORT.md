# R1-P3 · Phase 4 · Frozen SD1.5

**Neither mechanism cleared its gate.** Separate slopes increased SD1.5 validation NLL by 0.0174%. The aware sender tied the temperature sender at 52.71% accuracy and trailed always sending the surprising fact by 0.16 percentage points. The learned control showed an accuracy peak at the same prior strength for all three channels. That peak disappeared under log-loss.

The SD1.5 result is limited by weak interventions. The channel delivered its intended likelihood contrasts, but the neutral readout recovered almost no evidence, and the text prompts failed to produce an ordered prior in any domain. These measurements do not establish that the mechanism is absent from other diffusion receivers.

## What the interventions achieved

Each split has 60 independent scenes, ten per domain, with both facts crossed with every context and SNR. All 240 rendered images were unique. Matched images changed only inside the target panel. The domains were STOP/GO, 30/60, left/right, OPEN/CLOSED, star/circle and day/night. Color and shape vary together in some domains, so the task measures binary cue recovery.

| Paired half-difference in log-odds | Low | Mid | High |
|---|---:|---:|---:|
| Channel, fit | 1.500 | 3.000 | 5.000 |
| Channel, validation | 1.503 | 3.007 | 5.012 |
| SD1.5 neutral, fit | 0.00217 | 0.00353 | 0.00523 |
| SD1.5 neutral, validation | −0.00204 | −0.00285 | −0.00371 |
| MLP neutral, validation | 0.540 | 1.023 | 1.580 |

All three SD1.5 validation intervals include zero. The neutral score ranked the true F=1 image above its counterfactual in 25, 27 and 25 of 60 pairs respectively. The MLP did so in 59 of 60 at each strength. On pure noise, SD1.5 produced the intended sign in 13/24 biased domain-context cells on each split. Only 20/24 fit signs replicated. The MLP got 24/24 and all six ordered ladders on both splits.

**Symmetry check.** With shared channel noise, the exact pairwise Gaussian log-likelihood ratios are a common random offset plus or minus γ‖z₁−z₀‖²/[2(1−γ)]. The validation offsets had RMS 1.63, 2.31 and 2.98. Only the centered channel contrast flips exactly. Forcing opposite signs on the observed neutral scores would give the receiver information from an unavailable counterfactual. All oracle columns are audit-only.

## Calibration and identification

The factual endpoint uses balanced binary labels. The response endpoint fits the receiver's calibrated probabilities by soft cross-entropy. Reporting both separates prediction of ground truth from imitation of the receiver. All intervals are paired 95% percentile intervals.

| Receiver and endpoint | α [95% CI] | β [95% CI] | Relative NLL reduction vs temperature [95% CI] | Stable |
|---|---:|---:|---:|---|
| SD1.5 factual | 2.122 [0.328, 4.452] | 1.206 [0.204, 2.452] | −0.0174% [−0.0308, −0.0045] | No |
| SD1.5 response | 0.636 [0.337, 0.966] | 0.837 [0.763, 0.916] | 0.00028% [−0.00048, 0.00108] | No |
| MLP factual | 0.00042 [−0.00052, 0.00130] | 1.000 [0.698, 1.534] | 12.18% [1.40, 20.87] | Yes |
| MLP response | 1.020 [1.017, 1.023] | 1.003 [1.000, 1.006] | 0.0082% [0.0033, 0.0133] | No |

SD1.5's α−β intervals span zero for both facts [−0.084, 2.383] and responses [−0.472, 0.095]. A direct least-squares projection of the raw denoising contrast gives α=0.63562, β=0.83700 and validation R²=0.826. Much of that agreement is expected since the neutral score itself enters the design. Response α was 0.643, 0.631, 0.634 by SNR. Response β was 0.738, 0.812, 1.000, 0.841, 0.720 from strongest F=0 through strongest F=1 prompt. Neutral β equals one by construction. Both extreme prompts differed from the pooled slope. Factual α also drifted from 1.28 to 3.02.

The MLP passes the factual point-estimate gate, with a lower confidence bound below 5%. Its separate fit effectively drops the irrelevant prior on this balanced grid. Evidence-only NLL differs by under 0.000001. The MLP response slopes differ statistically but provide negligible extra predictive value.

### Validation against facts

| Model | SD NLL | Brier | Accuracy | ECE | MLP NLL | Brier | Accuracy | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 1.157787 | .35257 | .4872 | .27892 | .865983 | .27421 | .6256 | .22301 |
| Temperature | .695721 | .25128 | .5011 | .01494 | .622950 | .21905 | .6306 | .07155 |
| Prior only | .693147 | .25000 | .5000 | .00000 | .693147 | .25000 | .5000 | .00000 |
| Evidence only | .695356 | .25110 | .4917 | .02357 | .547086 | .18484 | .6778 | .07265 |
| Separate | .695842 | .25134 | .4911 | .02508 | .547086 | .18484 | .6778 | .07342 |
| Quadratic | .695796 | .25132 | .4933 | .02279 | .553296 | .18483 | .6839 | .06960 |

## One-attribute allocation

Each sender can choose one attribute. A has a conflicting fit-measured prior or the zero-prior reference. B is the adjacent paired template with neutral context, averaged over its two equally likely facts. The unsent input is pure noise. The receiver sees only its own observation and prompt. Temperature and separate senders predict the gain from sending each attribute using their response fits and the fit distribution of neutral scores conditional on fact and SNR. Both are evaluated on actual receiver outputs. The reported log-loss policy optimizes expected log-loss. The CSV and summary also score the unchanged accuracy decisions under log-loss.

| Policy | SD accuracy | SD log-loss | MLP accuracy | MLP log-loss |
|---|---:|---:|---:|---:|
| Naive max surprise | 52.87% | .691760 | 44.40% | .993287 |
| Always neutral | 53.75% | .691645 | 42.22% | 1.116047 |
| Temperature | 52.71% | .691991 | 48.01% | .992917 |
| Separate | 52.71% | .692006 | 48.08% | .992917 |
| Explicit bit | 75.00% | .346947 | 75.00% | .350283 |

SD1.5 relative accuracy gains were −0.31% [−2.35%, 1.88%] vs naive and 0.00% [−0.91%, 0.95%] vs temperature. MLP gains were 8.29% [5.41%, 11.33%] and 0.14% [−0.32%, 0.60%]. Neither reached 5% against both. Holding accuracy decisions fixed gives aware log-loss .691608 and 1.051611 respectively. The explicit bit sets A to the true binary value with certainty. It consumes one allocation slot. The AWGN latent channel has no specified bit code or blocklength, so physical rate equivalence is unverified.

### Does the peak move or vanish?

Each sequence runs from zero prior through four fit quartiles of absolute prior shift. Mean strengths are 0, .0031, .0107, .0223, .0366 for SD and 0, 1.454, 1.491, 2.446, 2.722 for the MLP. Value is the benefit of assigning the slot to A over B. Positive values favor A. The same allocations are compared under both scores.

| Receiver | Channel | Accuracy benefit in percentage points | Reduction in log-loss, nats |
|---|---|---|---|
| SD1.5 | Low | 0, −2.92, −1.25, 0, −0.83 | 0, −.00119, −.00112, .00010, .00057 |
| SD1.5 | Mid | 0, −2.08, −1.25, −1.67, .83 | 0, −.00071, −.00102, .00030, .00100 |
| SD1.5 | High | 0, −2.08, −1.25, −3.33, 0 | 0, −.00093, −.00123, .00063, .00154 |
| MLP | Low | 0, 0, 2.50, −2.92, −2.92 | 0, .066, .093, .134, .150 |
| MLP | Mid | 0, 2.92, 10.42, −.42, −1.25 | 0, .088, .159, .203, .268 |
| MLP | High | 0, 9.17, 15.00, 3.33, 3.33 | 0, .131, .230, .263, .424 |

SD1.5 showed no interior accuracy maximum and no monotone log-loss profile. All three peak intervals span bins 0–4. The MLP peaked in bin 2 at every strength. Under log-loss its point estimates increased monotonically, consistent with scoring-rule dependence. Only 20%, 34% and 49% of paired bootstrap draws were fully monotone, so the shape remains uncertain. Four bands also mix domains, and the control's two middle strengths are close. Neither aware-versus-baseline curve passed the moving-peak test.

## Methods and audit

- The real frozen fp16 VAE encoded posterior means at 256². Domain-specific γ used fit mean squared latent separations only. CLIP encoded 60 hypothesis prompts. The UNet score is the mean of SSE₀−SSE₁ over steps 150 to 850 by 100, with identical Gaussian draws across hypotheses and interventions. This is an unweighted denoising proxy for a likelihood ratio. No exact diffusion likelihood is claimed.
- Fit-only neutral logistic calibration maps raw scores to t. Its slope also converts each domain's mean pure-noise context-minus-neutral contrast into a. These are operational log-odds proxies. The balanced design supplies no external ground truth for a contextual prior. The control uses a fit-only domain matched filter and a 48/24-unit SiLU MLP trained on fresh AWGN draws with conditional probabilities .05, .15, .50, .85, .95.
- Fits include intercepts. The quadratic adds a², t² and at. ECE uses ten equal-width bins. Ties get half credit. Each estimate uses 2,000 template resamples, preserving the 30 rows per template and the 30 complete two-template sender pairs. Coefficient intervals condition on fixed axes and fitted receivers. Evaluation intervals condition on fitted policies. Stability flags require every pointwise interval for the slope change versus pooled to contain zero. This is an unadjusted diagnostic, with no equivalence margin. Distinctness requires the paired α−β interval to exclude zero. The moving-peak rule requires an interior rise and fall at all three strengths and a nondecreasing peak location with a net shift.
- GPU 3 had 60,464 MiB free. The measurement stage took 132.49 s (2.21 GPU-minutes), with 2.18 GiB peak allocated and 2.34 GiB peak reserved by PyTorch. Batch 32 covered 67,200 UNet examples including pure noise. The final CPU analysis and replay took 11.60 s. No confirmation images were generated. Phase 4 used 1000–1059 and 2000–2059 exclusively.
- Run `run_experiment.py` with the specified frozen interpreter and `-B`. The optional `--reuse` reads local measurements. Phase 5 alone uses `--confirm` and writes separate results. `verify_results.py` needs only the scripts, CSV and JSON. It reproduced all reported receiver estimates and intervals with maximum error 0. Independent raw-score and metric calculations differed by at most 3.33 × 10⁻¹⁶. The CSV contains logits, per-step errors, and actions (1 sends A, 0 sends B, −1 excludes the row). See `summary.json` for all intervals and cell outcomes and `sanity_check.json` for prompts, hashes, split and scale checks.
