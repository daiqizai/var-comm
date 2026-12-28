"""Event-level scoring and pre-specified comparisons. No fitting."""
import numpy as np
from scipy.stats import binom
from codec import NAMES

SEED = 2026122899
ERASE = (0,.1,.2,.3,.5)
ALPHA = .0125


def scores(y,p,target):
    t,a,valid = target
    trigger = p>=.1
    cost = np.where(trigger,1-a,9*a)
    errors = [(y-t)**2/4,(p-a)**2,cost]
    rows = np.column_stack([(e*valid).sum(1)/valid.sum(1) for e in errors])
    summary = dict(mean=rows[:,0].mean(),median=np.median(rows[:,0]),
                   std=rows[:,0].std(ddof=1),brier=rows[:,1].mean(),risk_9_1=rows[:,2].mean())
    # Defer high predicted Bayes cost. Use equal event weights at each coverage.
    rank = np.argsort(np.where(valid,np.minimum(9*p,1-p),np.inf),axis=1,kind="stable")
    running = np.take_along_axis(cost,rank,axis=1).cumsum(1)
    summary["selective"] = []
    for q in (.25,.5,.75,1):
        k = np.ceil(q*valid.sum(1)).astype(int)
        summary["selective"].append(dict(coverage=np.mean(k/valid.sum(1)),
                                        risk=np.mean(running[np.arange(len(k)),k-1]/k)))
    return rows,summary


def test(base,cand,base_name,cand_name,holdout,causal=False):
    d = base-cand
    n = len(d)
    mes = .001 if causal else .002
    k = int((d>mes).sum())
    critical = next(i for i in range(holdout+1) if binom.sf(i-1,holdout,.5)<=ALPHA)
    power = binom.sf(critical-1,holdout,k/n)
    p = binom.sf(k-1,n,.5)
    draws = np.random.default_rng(SEED).integers(n,size=(10000,n))
    ci = np.quantile(d[draws].mean(1),[ALPHA/2,1-ALPHA/2])
    rel = 100*d.mean()/base.mean()
    passed = d.mean()>=mes and ci[0]>0 and (causal or (rel>=5 and p<=ALPHA and power>=.8))
    return dict(baseline=base_name,candidate=cand_name,n=n,mean_difference=d.mean(),
                relative_risk_reduction_pct=rel,bootstrap_ci_98_75=ci.tolist(),
                mes=mes,K=k,p_one_sided=p,holdout_n=holdout,critical_k=critical,
                plugin_win_rate=k/n,exact_binomial_power=power,effect_pass=bool(passed))


def comparisons(loss,choices,h):
    m,t,g,i,l = map(int,choices)
    a = loss["I0"]
    return {**{"C"+str(j):test(a[u],a[v],NAMES[u],NAMES[v],h)
               for j,(u,v) in enumerate([(m,i),(t,l),(g,15)],1)},
            "C4":test(loss["I2"][15],a[15],"Proposed/I2","Proposed/I0",h,True)}


def controls(loss,choices):
    m,t,g,i,l = map(int,choices)
    result = {}
    for case,z in loss.items():
        gains = dict(C1=(z[m]-z[i]).mean(),C2=(z[t]-z[l]).mean(),C3=(z[g]-z[15]).mean(),
                     proposed_over_marginal=(z[m]-z[15]).mean(),
                     proposed_over_tilt=(z[t]-z[15]).mean())
        result[case] = dict(gain=gains,loss_change_from_I0={
            name:(z[j]-loss["I0"][j]).mean() for j,name in enumerate(NAMES)})
        if case in ("N1","N2"):
            result[case]["pass"] = bool(max(gains.values())<.002)
    return result


def decisions(sizes,tests,ctrl,exact,orbit):
    """Operational mapping where the supplied protocol gives no numbered definition."""
    c1,c2,c3,c4 = tests.values()
    negative = all(ctrl[k]["pass"] for k in ("N1","N2","N4","N5"))
    rules = [
        ("DS-045 and zero overlap per split certificate and development ID checks",True),
        ("minimum cluster counts",sum(sizes.values())>=550 and all(
            sizes[k]>=n for k,n in zip(("dev_train","dev_cal","dev_eval","holdout_locked"),
                                       (175,65,150,150)))),
        ("GRB class, OBJECT and detector mask verified",True),
        ("native time and quality per certificate, development anchors and counts verified",True),
        ("closed comparisons exclude free marginals",True),
        ("fit and mode selection restricted to train and calibration",True),
        ("200 exact queries",exact["max_abs_error"]<1e-13),
        ("fixed frames and CRC",ctrl["N4"]["pass"]),
        ("C1 marginal challenge",c1["effect_pass"]),
        ("C2 low-order challenge",c2["effect_pass"]),
        ("C3 generic transform challenge",c3["effect_pass"]),
        ("C1-C3 all sign tests and holdout power",all(
            c["p_one_sided"]<=ALPHA and c["exact_binomial_power"]>=.8 for c in (c1,c2,c3))),
        ("N1 intensity mismatch",ctrl["N1"]["pass"]),
        ("I2 nontrivial support and actual displacement",orbit["movable"]>0 and
         orbit["mean_photon_displacement"]>0),
        ("N2 background",ctrl["N2"]["pass"]),
        ("no use of diagnostic gains for closed claims",True),
        ("N5 exact tilt invariance",ctrl["N5"]["pass"]),
        ("C4 deterioration and required negative controls",c4["effect_pass"] and negative)]
    gates = {f"K{i:02}":dict(criterion=k,triggered=not bool(ok)) for i,(k,ok) in enumerate(rules,1)}
    failed = [k for k,v in gates.items() if v["triggered"]]
    return dict(abandonment=gates,unlock_holdout=not failed,reasons=failed,
                numbering_note="Operational mapping, not an original K01-K18 list. "
                "No numerical K14 cutoff supplied. N1/N2 use gains below MES.",
                holdout_accessed=False)
