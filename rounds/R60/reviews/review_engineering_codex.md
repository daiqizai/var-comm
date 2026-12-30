# R60 Adversarial AE Review — Engineering Value

**Recommendation: REJECT in the current form.** The analytical contribution and blind confirmation are defensible. The principal rejection risk is that the manuscript converts small, conditional information-value gains into engineering recommendations without establishing a sufficiently fair, costed comparison against practical alternatives.

I independently recomputed 1,212 R44 numerical comparisons from the underlying R26 utilities. Maximum absolute discrepancy against the archived CSVs was \(2.67\times10^{-15}\) nat. The principal problems are manuscript reporting, baseline interpretation, and reproducibility.

## A. Top 3 Reject-Risk Issues

### P0 — Table VI contains incorrect numbers and incompatible reference baselines

**Locations:** `paper/sections/08_niche_limitations_conclusion.tex:9–11,16,25–34,41,58`; `paper/sections/05_related_work.tex:30`.

Three material errors undermine the engineering conclusions.

1. **Incorrect M1 interleaving values.** At \(\rho=0.90/0.95\), Table VI reports \(+12.71/+4.91\) mnat. The CSV gives **+12.84/+5.14 mnat**.

2. **Wrong reference for joint-stress rows.** The caption declares every result relative to one-block Full. The joint-stress CSV records `gain_over_static_nat`. The reported zero means fallback to Static. Relative to the stationary one-block Full reference, that same L3 result is **−10.739 mnat**.

3. **Unconditional dominance contradicts the evidence.** Table II and the conclusion assert dominance whenever delay or cooperation permits. Yet L3 interleaving loses at \(\rho=0.95\), and the L1 cooperating PCA baseline has a confidence interval spanning zero.

**Evidence:** R44 `r44_interleaving_coherence.csv:24–25,33–34`; `r44_equal_budget_protection.csv:10,24–26`; `run_r44_c1.py:870–896`.

Furthermore, \(\rho\) is an assumed mixture weight, with induced pairwise correlation \(\rho/2\). It is not a measured temporal coherence coefficient. The original R44 report explicitly acknowledges this distinction at `REPORT.md:193`.

**AE objection:** The paper cannot claim a physically established deployment boundary from a sensitivity model and a table containing inconsistent comparators.

### P1 — The strongest available competitors are selectively omitted

**Locations:** `paper/main.tex:35`; `paper/sections/02_system_model.tex:10,17,62–78`; `paper/sections/06_aloi_confirm.tex:53–56,75–87`; `paper/sections/08_niche_limitations_conclusion.tex:10,30,41`.

**The most damaging omission is already in the repository.**

The tested two-camera RS(3,2) baseline sacrifices auxiliary task \(B\). The original independent R44 audit also evaluates a compressed systematic alternative retaining \(B\). I independently reproduced its positive point differences against FP32 Full.

| COIL regime | Published RS(3,2), no B | Compressed RS(3,2), with B |
|---|---:|---:|
| L1 | −288.06 | **+1.92** |
| L2 | −238.80 | **+11.75** |
| L3 | −181.39 | **+37.37** |
| M1 | −103.34 | **+6.47** |

All values are mnat. The compressed alternative remains an analytical counterfactual requiring appropriate packet assembly.

**Evidence:** `rounds/R44/reviews/R44_audit_C1_codex.md:441–468`; R44 `REPORT.md:163,189`.

The manuscript includes the favorable three-camera INT8 counterfactual while omitting this analogous two-camera result. A skeptical reviewer will legitimately question baseline selection.

Two additional problems compound this risk.

- **An omitted frozen competitor.** At common \(w=0.20\), DINOv2-B `Frozen_CP` achieves Full−Six of **3.909 mnat**, exceeding LearnedAttn's **2.691 mnat**. Their paired difference is \(+1.218\;[-1.761,+4.156]\) mnat, so superiority remains unresolved. LearnedAttn retains higher total utility. See `experiments/R55-CONFIRM_aloi_bifurc_blind/table_a_common_weight.csv:2,8`.
- **The ≈2 mnat headline is a difference of adaptation gains evaluated at receiver-specific midpoints.** It does not establish deployable throughput, recognition improvement, or net economic benefit. Moreover, the auxiliary reward \(w u_o(1)\) changes with the receiver, even at common \(w\).

There is also a demonstrably incorrect baseline designation. `02_system_model.tex:68` calls Oracle an upper bound, while the implemented Oracle freezes its environment-specific actions on development data. On blind DINO-B QG, Oracle−Static is **−4.0075 mnat**. See R54 `bifurc_core.py:448–455,468–481` and R55 `table_b_dev_midpoint.csv:6`.

### P2 — Citation and reproducibility assurances exceed the available evidence

**Locations:** `paper/sections/01_intro.tex:4–6`; `05_related_work.tex:4,9,12,15,19,27–32`; `09_appendix.tex:14–17,143,156–163`; `paper/README_REPRODUCE.md:15–30`.

The strongest specific findings are:

- **Gate3R is mischaracterized.** It evaluates geometric-prior selection using MapAnything/DINOv2 and Pow3R/CroCo. It does not demonstrate VGGT-based degraded-camera rejection or transmitter adaptation. [Gate3R, §§2–3](https://arxiv.org/pdf/2612.41763).
- **Wang's theorem is incompletely qualified.** Atomic delivery dominates for convex utility, reverses for concave utility, and ties for affine utility. Table II suppresses these conditions. [Wang et al., Theorem 1](https://arxiv.org/html/2612.23055v1).
- **Publication status is stale.** `paper/refs.bib:184–194` cites Bo et al. only as a 2025 preprint. The corresponding D-NTSCC work appeared in IEEE Transactions on Communications, vol. 74, pp. 9669–9684, 2026. [Published record](https://dblp.org/rec/journals/tcom/BoTN26.html).
- **Full-text verification is overstated.** The manuscript claims primary full-text verification throughout, while `rounds/R56/literature/R56_lit_novelty_distinction.md:30,34` explicitly distinguishes abstract-only verification and classical anchors.
- **The introductory claim that the literature generally assumes interchangeable receivers lacks supporting evidence.** The cited studies establish particular methods, not this field-wide belief.

Finally, Appendix A gives invalid channel distributions. `09_appendix.tex:14,16` assigns \(P_E(000)=9/32\) and \(P_O(000)=7/32\). Both distributions sum to \(30/32\). The correct values are **11/32 and 9/32**, consistent with Section II and the experiment code. This directly compromises reproducibility even though the subsequent utility differences cancel the outage term.

## B. Verified Exact Checks

### B1. R44 external baselines

All values below are independently checked in mnat. File references are relative to `experiments/R44-C1_finite_history_real_protocol/`.

| Table VI configuration | L3 | M1 | Verdict |
|---|---:|---:|---|
| Interleave, \(\rho=0\) | +297.06 | +151.45 | PASS |
| Interleave, \(\rho=.90\) | +8.24 | **+12.84** | M1 incorrect |
| Interleave, \(\rho=.95\) | −1.25 | **+5.14** | M1 incorrect |
| RS(3,1) PCA256 FP32 | +105.00 | +76.31 | PASS |
| RS(3,1) INT8 AAB | +311.94 | +144.86 | PASS, analytical |
| RS(3,2) FP32 no B | −181.39 | −103.34 | PASS |

Sources include `r44_interleaving_coherence.csv:20–37` and `r44_equal_budget_protection.csv:24–45`.

The four break-even mixture weights are correct.

| L1 | L2 | L3 | M1 |
|---:|---:|---:|---:|
| 0.926111 | 0.956769 | 0.943403 | 0.983390 |

The \(+2\)-block delay, outage reduction from 31.25% to 12.50%, and 19.9–59.2× point-estimate ratios also check out. However, M1's Full−Static interval is \([-2.418,+7.568]\) mnat, making the 59.2× ratio especially fragile.

Source: `r44_stationary_policies.csv:316`; `r44_summary.json:55–60`.

**Joint stress at \(p_{\rm sw}=.05,\varepsilon=.20\)**

| Extra delay | Full 1b | D+Rep5 | Full+Rep5 |
|---|---:|---:|---:|
| 0 | 0 | +1.1001 | +1.2260 |
| 2 | 0 | 0 | +0.1758 |
| 4 | 0 | 0 | 0 |

These values match `r44_joint_drift_bsc.csv:635–649,731–745,827–841` **relative to Static**.

At the manuscript's reference price of 1 mnat/bit, the \(+0.1758\) mnat result becomes **−4.8242 mnat** before additional physical overhead. The manuscript should show this explicitly.

The data establish joint degradation and threshold-induced fallback. They do not establish a general multiplicative attenuation law. Under drift, the unordered \((D,E)\) statistic also loses temporal information. The causal HMM comparator already exists in `r44_drift_staleness.csv:232–236`.

### B2. Feedback accounting

| Scheme | Raw bits at \(H=16\) | Audit |
|---|---:|---|
| Static(dev) | 0 | Correct |
| RX action | 1 | Correct, conditional on RX knowledge |
| D | 6 | Correct, 33 states |
| Full | 9 | Correct, 289 states |
| Six | **18** | Missing explicit manuscript cost |
| Raw history | 48 | Valid alternative representation |
| Rep-5 | 5 | Repeated action bit, not repeated D or Full statistic |

`02_system_model.tex:75–78` and `08_niche_limitations_conclusion.tex:52` appropriately acknowledge RX knowledge and excluded framing, CRC, FEC, synchronization, and packet identification costs.

The outstanding inconsistencies are:

- R44 `r44_state_id_scaling.csv:62` gives Six **18 enumerative bits**, whereas `r44_stationary_policies.csv:225` charges **25 bits** for the unconstrained count-space encoding.
- One-bit action feedback is available to Six as well, provided the same RX-side policy information is supplied.
- R44's BSC-aware TX redecision requires knowledge of the relevant utility and channel model. R55's direct action-bit corruption uses a different decoder.
- The update cadence, sliding-window memory, control-message synchronization and forward action-header cost remain unspecified.

I verified all **300 archived R55 net-utility entries** for 1-, 6-, and 9-bit feedback with zero numerical discrepancy.

### B3. Bibliography integrity

- **24/24 citation keys resolve.** No missing or unused BibTeX records were detected.
- All 73 internal TeX references resolve.
- Ahmed–Wagner's 2012 publication, Jacoby–Zamir's 2024 ISIT publication, Tarimo's WCL 2026 attribution, and Wang's preliminary GLOBECOM 2026 acceptance are supported by the records. [Ahmed–Wagner](https://arxiv.org/abs/1002.2971), [Jacoby–Zamir](https://doi.org/10.1109/ISIT57864.2024.10619295), [Tarimo](https://arxiv.org/abs/2612.28386), [Wang](https://arxiv.org/html/2612.23055v1).
- The van Rooyen normalization concern is legitimate, although the manuscript could simply state its own normalization. [§4.1](https://arxiv.org/pdf/2611.00510#page=12).
- The deterministic Gil–Pelaez inversion used in `04_theory.tex:137,176` lacks its primary citation. Add [Gil-Pelaez, Biometrika, 1951](https://doi.org/10.1093/biomet/38.3-4.481).

### B4. Reproducibility and SHA-256 registry

| Appendix C artifact | Verified prefix | Result |
|---|---|---|
| R54/R55 frozen bundle | `94ad78f4dccbe270` | PASS, private cache |
| R55 decoded manifest | `93527f2dc4a5ba07` | PASS, recomputed |
| R58 frozen bundle | `121e828062eb3bde` | PASS, private cache |
| R58 preregistration | `44c83f42367b3542` | PASS |
| R58 public manifest | `0139f35182f389d5` | PASS |
| R59 abort receipt 1 | `d3e9a8c76889ff3a` | PASS |
| R59 abort receipt 2 | `f76f8c42b96d25c1` | PASS |
| R59 JPEG manifest | `e8cfc0e2141bc63a` | PASS, recomputed |

**All eight digests match**, including their printed suffixes. All 32 head-weight files, five backbone artifacts and ten R44 ledger entries also matched.

However, `09_appendix.tex:157` incorrectly associates the decoded manifest with 7,200 views. Exactly **7,200 identities were checked, 4,800 PNGs decoded and hashed, and 2,400 calibration views skipped**. See R55 `summary.json:22–28` and R54 `eval_confirm_blind.py:295–337`.

| Reproduction entrypoint | Finding |
|---|---|
| `paper/build.sh:3–10` | Valid shell syntax. Tectonic 0.17.0 available. No automatic TeXLive fallback. |
| Fig. 1 script | PASS, reproduced in memory. Output remains under `rounds/R56/paper/`. |
| Fig. 2 script | PASS with private R54 bundle. Output remains under R57-A1. |
| Fig. 3 script | PASS, writes both experiment and manuscript copies. |
| R58 protocol tests | Correct argument names. Requires private weights, bundles, historical attempt locks, partial JPEG cache and real DEV `.pbdata`. |

All three regenerated figure PDFs matched their manuscript copies after removing creation-date metadata.

The default `python3 -I -B` environment lacks NumPy and Matplotlib here. The frozen Python 3.10 environment supports the figure workflows. The README does not specify that environment.

Critically, I also reproduced **300 gross ALOI contrasts exactly using only the committed public manifest and NPZ**. A public numerical replay is therefore practical without distributing private weights or bundles.

## C. Concrete Minimal Evidence-Based Fixes for R60

| Priority | Required revision |
|---|---|
| P0 | Correct M1 to +12.84/+5.14. Split Table VI into external comparisons against Full and joint-stress gains against Static. |
| P0 | Correct Appendix A outage probabilities to 11/32 and 9/32. Replace unconditional dominance language with conditional empirical findings. |
| P1 | Include the compressed RS(3,2)+B counterfactual, Frozen_CP common-weight results, and drift-aware causal HMM comparator. |
| P1 | Add a signaling table covering 0/1/6/9/18/25/48 bits, decision location, required shared information, update cadence, and omitted overheads. |
| P1 | Rename the implemented Oracle to `StateAware(dev)`. Reserve “upper bound” for the evaluation-law-optimal genie. |
| P1 | Report the reference-price net result for joint stress. Define L1–M1 degradation settings using R26 `run_r26_c1_p1fix.py:120–129`. |
| P2 | Correct Gate3R and Wang descriptions, update Bo's publication, qualify verification depth, and remove unsupported field-wide assumptions. |
| P2 | Provide a public CPU replay using manifest decision rates and archived utilities, separate private custody tests, specify dependencies, and document figure-copy steps. |

**Suggested replacement for the engineering conclusion**

> On the tested COIL-100 configurations, three-block interleaving exceeds one-block adaptation below configuration-dependent residual-mixture thresholds. Cooperating-camera protection can also yield substantially larger gross gains. Higher-order feedback therefore merits consideration primarily under constrained latency and camera cooperation, subject to application-specific utility and signaling costs. Positive net benefit under measured wireless deployment conditions remains unestablished.

**Final assessment.** R60 can resolve the principal reporting and baseline-fairness objections using existing artifacts, without consuming additional GPU budget or opening another holdout. A deployment-level engineering claim would still require independently justified physical overheads and channel conditions.

This was a read-only audit of `62622aa18`. No files were modified, no model inference was executed, and Objectron blind evaluation remains `NOT_RUN`. Figure verification used in-memory output redirection. A fresh LaTeX compilation and the complete write-producing protocol suite were not executed under the read-only filesystem restriction.