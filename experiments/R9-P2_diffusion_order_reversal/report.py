"""Render the R9-P2 findings from verified estimates in results/."""
import guard
import json
import csv

R = guard.ROOT / "results"


def read(name):
    return json.loads((R/name).read_text())


a = read("stage_a_summary.json")
b = read("stage_b_summary.json")
v = read("verification.json")
gates = read("gate_verdict.json")
assert v["verification"] == "PASS" and gates["overall"] == "KILL"
assert read("holdout_guard_log.json")["violations"] == 0
with (R/"stage_b_intervals.csv").open() as handle:
    estimates = {tuple(row[:3]): list(map(float, row[3:])) for row in list(csv.reader(handle))[1:]}
grid = ["0.25", "0.5", "1.0", "1.5", "2.0", "3.0", "4.0"]
conditions = {"cal": "Coupled, calibrated", "raw": "Coupled, raw",
              "dec_cal": "Decoupled, calibrated", "dec_raw": "Decoupled, raw"}
out = []


def paragraph(s):
    out.append(s.strip()+"\n")


def table(names, rows):
    def line(cols):
        return "| " + " | ".join(map(str, cols)) + " |"
    paragraph("\n".join([line(names), line(["---"]*len(names))] + [line(row) for row in rows]))


def point(c, d, k, scale=100):
    return f"{scale*estimates[c, d, k][0]:.3f}"


def interval(c, d, k):
    x, _, lo, hi = estimates[c, d, k]
    return f"{100*x:.3f} [{100*lo:.3f}, {100*hi:.3f}]"


def primary(d, k):
    return interval("cal", d, k)


paragraph(r"""
# R9-P2 · Blind-4 | Does equal evidence reverse the diffusion order effect?

**KILL.** The calibrated coupled flow favored the early positive pulse at both primary amplitudes.
The positive-decision contrast increased from **+7.29 to +47.47 percentage points**.
Of 16,384 paired DEV sources, 1,194 favored the early pulse at 0.5 and 7,777 did so at 3.
None favored the late pulse at either amplitude. Across the entire seven-point grid,
even the smallest continuous final log-odds difference was positive (+0.779).
The observed reversal count was **0/16,384**.

The nonseparable interaction passed its own gate. Relative to adding isolated effects, joint pulses reduced
the primacy contrast by 2.09 pp at 0.5 and 7.56 pp at 3. That additional suppression at 3 was too small
to turn primacy into recency. The conjunction required all eight gates.

## Registered decision

Intervals are simultaneous 95% bands. D, J and differences of rates use percentage points (pp).
W is a percentage. PM means early positive then late negative. MP reverses the signs.
Every order contrast subtracts MP from PM.
""")
tests = [
    ("D(0.5), lower ≥ +3 pp", primary("0.5", "D")),
    ("D(3), upper ≤ −3 pp", primary("3.0", "D")),
    ("W, lower ≥ 2%", primary("pair", "W")),
    ("J(0.5) − J(3), lower ≥ +4 pp", primary("pair", "J_gap")),
    ("FNR change at 3, CI disjoint from [−5, +5] pp", primary("3.0", "FNR_diff")),
    ("1D calibrated control, zero direction reversals", "0, analytic and numerical"),
    ("Bayesian order changes, exactly zero", "0/16,384 at every d"),
    ("Both primary convergence CIs within ±0.5 pp", "0.000 [0.000, 0.000] at both")]
table(["Gate", "Requirement", "Estimate [CI] or check", "Verdict"],
      [[k, *test, val] for (k, val), test in zip(gates["gates"].items(), tests)])
paragraph(r"""
At 3, early-positive ordering reduced rare misses by 70.23 pp but increased common false alarms
by 44.94 pp. Balanced error fell by 12.64 pp while mean Brier loss increased by 0.3285.
The two metrics weight the common class differently. A large factual consequence can occur without recency.

## Stage A · Counterexamples

| Response | d = 0.5 | d = 3 | Interpretation |
| --- | ---: | ---: | --- |
| $2\tanh(d)-d$ | +0.424234 | −1.009890 | Positive crossing at 1.915008048 |
| $0.25\tanh(2d)-0.75\tanh(d/4)$ | +0.097134 | −0.226365 | Each subpopulation has a fixed direction under a linear logit followed by a bounded readout. Saturation changes their relative contributions. |
| $0.8\tanh(d)-0.5d$ | +0.119694 | −0.703956 | The first map has derivative at most 0.8. A contraction suffices for a crossing. |

### Exact 1D control

For $F=\pm1$ with positive prior 0.1, the noisy mixture has
$C_s(x)=0.9\Phi((x+1)/s)+0.1\Phi((x-1)/s)$ and
$T_{a\to b}=C_b^{-1}\circ C_a$. Starting at the final decision boundary
$x_* = 0.2^2\log(9)/2$, undo the three transports and both impulses in reverse order.
The initial upper-tail mass above the resulting point gives the positive-decision probability.
Independent forward midpoint shooting starts at 1.5, splits at 1 and 0.4, and ends at 0.2.
The table reports population PM minus MP as fractions. The JSON also includes the 128-step check.
""")
table(["d", "Raw exact", "Raw 64", "Raw 1024", "Calibrated exact", "Cal. 64", "Cal. 1024"],
      [[d]+[f"{a[unit][key][i]:+.6f}" for unit in ["raw", "calibrated"]
            for key in ["exact", "midpoint64", "midpoint1024"]] for i, d in enumerate(a["d"])])
paragraph(r"""
Let $b=-\log 9$ and $\ell=b+2x/s^2$. The posterior mean is $\tanh(\ell/2)$.
Substituting $dx/ds=(x-\tanh(\ell/2))/s$ gives

$$\frac{d\ell}{ds}=-\frac{\ell-b}{s}-\frac{2\tanh(\ell/2)}{s^3},\qquad
\partial_\ell\frac{d\ell}{ds}=-\frac1s-\frac{\mathrm{sech}^2(\ell/2)}{s^3}.$$

For decreasing $s$, the early-to-late flow expands every positive log-odds gap by at least
$1/0.4=2.5$. Calibrated kicks $\Delta x=\pm s^2d/2$ open a $2d$ gap, then subtract $2d$
after expansion, leaving at least $3d>0$. Final scalar transport preserves strict order.
The maps are increasing and onto, and the initial density is positive everywhere.
The distinct thresholds therefore enclose positive probability for every finite $d>0$.
Raw equal displacements deliver 6.25 times as much instantaneous evidence late as early.
Their sign change shows the sensitivity to units.

## Stage B · Coupled flow

Independent $P(F=+1)=0.1$ and $P(H=+1)=0.5$ generate
$X_0=(F(1+cH),H)$ with $c=0.6$ or $0$. Each starting state adds $1.5Z$ with standard Gaussian
$Z$ in two dimensions. The same F, H and Z are reused across conditions.
For each centroid $\mu_{fh}$ compute weights proportional to
$p_fp_h\exp(-\|x-\mu_{fh}\|^2/(2s^2))$. Their normalized mean $m$ yields the score
$(m-x)/s^2$ and drift $(x-m)/s$. The implementation factors the four weights by H for the mean
and by F for the log-odds.

At fixed second coordinate the log-odds derivative is the difference in conditional first-coordinate
means given positive and negative F, divided by $s^2$. It lies in $[2(1-c),2(1+c)]/s^2$.
Every calibrated nonzero pulse uses 47 bisections with a checked monotone bracket.
The decision is $\mathbf 1[\ell_{0.2}>0]$. For each source, subtract the two order decisions to get $\Delta$.
Then $D=E\Delta$ and $W=P(\Delta(0.5)=1,\Delta(3)=-1)$.
The separable comparison thresholds $L(a,0)+L(0,b)-L(0,0)$ separately for each sign order
and each source, retaining arbitrary isolated nonlinear responses. $J=D-D_{\rm sep}$ measures
the discrepancy on the decision scale.

### Decision contrasts and convergence

All columns except d use pp. The last column is the paired change when doubling integration steps.
""")
for c, label in conditions.items():
    paragraph("#### "+label)
    table(["d", "D [CI]", "D sep", "J [CI]", "D128", "128 − 64 [CI]"],
          [[d, interval(c, d, "D"), point(c, d, "D_sep"), interval(c, d, "J"),
            point(c, d, "D128"), interval(c, d, "convergence")] for d in grid])

paragraph("### Within-source reversals and interaction")
table(["Condition", "Reversals", "W (%) [CI]", "J gap (pp) [CI]"],
      [[label, round(16384*estimates[c, "pair", "W"][0]), interval(c, "pair", "W"),
        interval(c, "pair", "J_gap")] for c, label in conditions.items()])
paragraph(r"""
Raw coupled D is negative throughout, even though 417 individual sources switch from primacy to recency.
In the decoupled flow, raw D crosses between 0.5 and 1, consistent with Stage A.
Calibration removes all observed within-source switches in both models.
Nuisance coupling increases the observed calibrated interaction gap from 0.96 to 5.47 pp.
It changes the response magnitude without overcoming the early evidence advantage on this grid.
The 1D proof does not establish a universal 2D theorem.

### Delivered evidence and continuous responses

The first two numeric columns are mean absolute instantaneous log-odds changes for raw coupled
pulses, averaging the two early sign choices and the four nonzero late paths. Calibrated values
equal d at both windows. Subsequent columns are coupled mean PM minus MP contrasts in final
posterior probability, Brier loss against the true positive indicator and final log-odds, in natural units.
""")
table(["d", "Raw early", "Raw late", "Cal. prob.", "Cal. Brier", "Cal. log-odds",
       "Raw prob.", "Raw Brier", "Raw log-odds"],
      [[d]+[f"{x:.3f}" for x in b["dev"]["raw64"]["mean_abs_evidence"][i]]+
       [point(c, d, k, 1) for c in ("cal", "raw") for k in ("probability", "Brier", "log_odds")]
       for i, d in enumerate(grid)])
paragraph(r"""
### Factual error rates

Values in each cell give PM / MP in percent. FNR conditions on 1,639 rare sources and FPR on
14,745 common sources. Balanced error is their unweighted mean. All rate and difference
intervals, including the refined integration, are in [the interval table](results/stage_b_intervals.csv).
""")
for group in [("cal", "raw"), ("dec_cal", "dec_raw")]:
    table(["d"]+[conditions[c]+" "+k for c in group for k in ("FNR", "FPR", "BE")],
          [[d]+[" / ".join(point(c, d, k+"_"+arm) for arm in ("pm", "mp"))
                for c in group for k in ("FNR", "FPR", "BE")] for d in grid])
paragraph(r"""
### Linear and Bayesian references

For each window regress final log-odds minus the unperturbed value on all signed isolated amplitudes
through zero. Local slopes use each source's own isolated responses. Global slopes average over
calibration sources. For each condition and model, fit a positive-slope logistic calibration on isolated
calibration predictions against F and threshold at 0.5. These diagnostic fits never use paired-pulse
outcomes as training targets. The fixed per-source slope difference rules out an individual sign switch
under a monotone readout. The table gives linear D in pp. Strong shrinkage toward the rare prior
can leave both orders below threshold, especially for raw pulses.
""")
table(["d", "Cal. local", "Cal. global", "Raw local", "Raw global"],
      [[d]+[point(c, d, k) for c in ("cal", "raw") for k in ("local", "global_linear")] for d in grid])
paragraph(r"""
Bayesian fusion adds the opposite messages to the initial log-odds. Their sum vanishes identically.
There were zero decision changes for every amplitude, including a check with sequential addition.
The state interventions propagate through nonlinear reverse flow between messages. Their final
effect need not equal the sum of likelihood increments applied to one fixed observation.

## Reproducibility and limits

The [freeze record](results/freeze.json) binds equations, fits, thresholds and source hashes before DEV.
PCG64 SeedSequence pairs are [902, 1001] for 2,048 calibration sources, [902, 2001] for 16,384 DEV
sources, and [902, 3001] for 19,999 paired source resamples. Each draw reuses one set of source
indices across all conditions and recomputes class denominators. Calibration remains fixed.
The empirical 95th percentile of the maximum absolute centered deviation divided by each bootstrap
sample SD was 3.994506 across 848 columns. Bands use estimate ± critical value times SD, without
clipping. Columns constant across resamples receive zero width. In particular the bootstrap cannot
create an unobserved reversal. The zero-width W band is a property of this empirical procedure,
not proof of a zero population rate.

All seven arms use 24 + 28 + 12 midpoint steps on the three segments, or twice these counts in the
refinement. Each complete path has 128 or 256 score evaluations. Identical prefixes and the null path
are reused. Bisection and posterior readouts cost additional arithmetic. Two ternary signs use four
forward bits, with zero feedback and public times and amplitudes. Linear and separable controls
use extra diagnostic trajectories. No claim of equal total computational cost is made.
""")
paragraph(f"""
[Verification](results/verification.json) replayed the arrays, independently rebuilt all 848 intervals,
and checked {v['checked_bisections']:,} distinct calibrated pulse solves across both splits and resolutions.
Maximum residual against direct four-mode log weights was {v['independent_residual']:.3g}.
Maximum absolute score error was {v['score_max_abs']:.3g} against a five-point central difference
of the mixture log density on calibration states at all four knots and both coupling strengths.
All saved source arrays and estimates were finite. The [audit log](results/holdout_guard_log.json)
recorded zero holdout violations. Only synthetic CPU sources were used.
""")
paragraph(r"""
The [primary CSV](results/stage_b_per_source_primary.csv) stores zero-based source IDs, F, H,
and seven-bit decision masks for L = 0.5 and H = 3 at both resolutions. Bits from least to most
significant follow PM, MP, positive early only, negative early only, positive late only,
negative late only, null. The sep field is the signed 64-step separable decision contrast.
The full log-odds arrays stay in the ignored cache. Regenerate them before verification on a fresh copy.

Run from this directory with the frozen interpreter.

~~~bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p .cache results
export XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache" HOME="$PWD/.cache"
py=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$py" -B run_stage_a.py && "$py" -B run_stage_b.py && "$py" -B verify.py && "$py" -B report.py
~~~
""")
(guard.ROOT/"REPORT.md").write_text("\n".join(out))
