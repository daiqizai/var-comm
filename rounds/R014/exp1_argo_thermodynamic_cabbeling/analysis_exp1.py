"""Locked estimands and entity-paired inference from the single evaluation."""
import csv
import gzip
import io
import json
import numpy as np
from scipy.stats import binom,binomtest

if __package__:
    from . import codec as c
    from . import eos80 as e
    from . import profiles as p
    from .freeze import save,native
    from .run_exp1 import replay
    from .diagnostics import rms,LAM
    from .audit_selfcheck import audit,compare_summary,privacy
else:
    import codec as c
    import eos80 as e
    import profiles as p
    from freeze import save,native
    from run_exp1 import replay
    from diagnostics import rms,LAM
    from audit_selfcheck import audit,compare_summary,privacy

ALPHA=.0125
NBOOT=10000
WEIGHTS=np.arange(5)/4
LABELS=[base+"_"+k for base in ("B09","Proposed") for k in c.POLICIES]

def ci(a):
    return np.quantile(a,[ALPHA/2,1-ALPHA/2])

def inference(ref,target,mes,threshold,idx,den=None):
    n=len(ref)
    delta=ref-target
    scale=ref if den is None else den
    wins=int((delta>mes*ref.mean()).sum())
    prob=binomtest(wins,n,.5,alternative="greater").pvalue
    critical=next(k for k in range(n+1) if binom.sf(k-1,n,.5)<ALPHA)
    draws=delta[idx].mean(1)
    gain=delta.mean()/scale.mean()
    interval=ci(draws)
    return dict(reference=ref.mean(),target=target.mean(),delta=delta.mean(),relative=gain,
                CI98_75=interval,relative_CI98_75=ci(draws/scale[idx].mean(1)),
                MES=mes*ref.mean(),wins=wins,n=n,p_one_sided=prob,critical_wins=critical,
                plugin_power=binom.sf(critical-1,n,wins/n),
                passed=gain>=threshold and interval[0]>0 and (den is not None or prob<ALPHA))

def ledger(states,f,idx,rows):
    # n x ledger x q x policy. Keep the common erasure cost out of subtractions.
    red=states.copy()
    red[:,:,:,0]=0
    costs=np.stack([c.risk(red,q) for q in c.Q],axis=2)
    means=costs.mean(0)
    winners=means.argmin(-1)
    zero=states[:,0,0,0]
    table={}
    for j,total in enumerate((128,137)):
        table[total]=dict(data_bytes=[64,64] if j==0 else [68,69],
                calibration=[LABELS[k] for k in f["channel"][total]],
                envelope=[LABELS[k] for k in winners[j]],
                R_star=means[j].min(-1)+np.array(c.Q)*zero.mean(),
                policies={name:dict(L00_L10_L01_L11=states[:,j,k].mean(0),
                                     R=means[j,:,k]+np.array(c.Q)*zero.mean())
                          for k,name in enumerate(LABELS)})
    lo,mid,hi=winners[0]
    first,second=states[:,0,lo].mean(0),states[:,0,hi].mean(0)
    d=first[3]-second[3]
    s=(second[1:3]-first[1:3]).mean()
    M=means[0,1,mid]
    table["necessary"]=dict(d=d,s=s,M=M,d_min=.25*M,s_min=.125*M,passed=d>=.25*M and s>=.125*M)
    def adaptive(l,h):
        return (costs[:,0,0,l]+costs[:,0,2,h])/2
    ad=adaptive(lo,hi)
    swapped=adaptive(hi,lo)
    fixed=costs[:,1,1,winners[1,1]]
    free=costs[:,0,1,mid]
    table["free_G_rel"]=(free-ad).mean()/M
    table["adaptive_bytes"]=[64,64,9]
    table["q"]=c.Q
    table["adaptive_R"]=ad.mean()+zero.mean()/4
    table["fixed_R"]=fixed.mean()+zero.mean()/4
    table["fair_M"]=fixed.mean()
    a,_,b=f["channel"][128]
    deployed=adaptive(a,b)
    lock=costs[:,1,1,f["channel"][137][1]]
    table["cal_locked"]=inference(lock,deployed,0,.05,idx,lock)
    table["cal_locked"]["vs_fixed_envelope"]=(fixed-deployed).mean()/fixed.mean()
    table["cal_locked"]["N3_expected"]=(fixed-(deployed+adaptive(b,a))/2).mean()/fixed.mean()
    test=inference(fixed+zero/4,ad+zero/4,0,.05,idx,fixed)
    # Also re-optimize the population envelopes inside each paired bootstrap.
    def minima(mat):
        return np.concatenate([mat[k].mean(1).min(1) for k in np.array_split(idx,50)])
    fixed_boot=minima(costs[:,1,1])
    ad_boot=(minima(costs[:,0,0])+minima(costs[:,0,2]))/2
    test["fixed_winner_CI"]=test["CI98_75"]
    test["fixed_winner_relative_CI"]=test["relative_CI98_75"]
    test["CI98_75"]=ci(fixed_boot-ad_boot)
    test["relative_CI98_75"]=ci(1-ad_boot/fixed_boot)
    test["relative"]=1-ad.mean()/fixed.mean()
    test["passed"]=test["relative"]>=.05 and test["relative_CI98_75"][0]>0
    test["binomial_diagnostic_only"]=True
    # Draw from balanced low/high copies of every *other* float. The exact
    # permutation expectation is independent of the assigned true environment.
    n=len(rows)
    rng=np.random.default_rng(p.SEED)
    order=rng.permutation(n)
    other=np.empty(n,int)
    other[order]=np.roll(order,1)
    low=rng.permutation(np.arange(n)%2)[other].astype(bool)
    shuffled=np.where(low,ad,swapped)
    shuffled_mean=(ad+swapped)/2
    control=dict(expected_G_rel=(fixed-shuffled_mean).mean()/fixed.mean(),
                 random_G_rel=(fixed-shuffled).mean()/fixed.mean(),
                 shuffled_R=shuffled_mean.mean()+zero.mean()/4)
    for i,row in enumerate(rows):
        row.update(L00=zero[i],adaptive_M=ad[i],fixed_M=fixed[i],shuffled_M=shuffled_mean[i])
        for j,total in enumerate((128,137)):
            for k in range(len(LABELS)):
                for state,v in zip(("10","01","11"),states[i,j,k,1:]):
                    row[f"{total}_{k}_{state}"]=v
    return table,test,control

def budget(m,b,f):
    overhead=[0,4,4,4,8,4,4,4,4,4,8,4][m]
    structure=2 if m==11 else 0
    pad=b-8 if m==0 else int(m==10 and b==32)
    index=(b-16)//3 if m==10 else 0
    size=b-8-overhead-structure-index-pad
    result=dict(header=8,scales_offsets=overhead,structure=structure,depth_indices=index,
                values=size,pad=pad)
    assert sum(result.values())==b
    if m==3:
        k=f["settings"][b][m]
        result["rho_theta_split"]=[k,size-k]
    if m in (9,11):
        setting=f["settings"][b][m]
        tids=[setting[0]] if m==9 else setting["templates"]
        result["bit_counts_8_6_4"]={i:[c.templates(size)[i].count(v) for v in (8,6,4)] for i in tids}
    return result

def main_table(y,results,f,rows):
    n=len(y)
    basins=np.array([row["basin"] for row in rows])
    loss=np.stack([e.loss(v,r["hats"]) for v,r in zip(y,results)])
    hats=np.stack([r["hats"] for r in results])
    r0,c0=e.tasks(y)
    errors=np.empty((n,2,12,2))
    table={}
    for j,b in enumerate((32,64)):
        table[b]={}
        for m,name in enumerate(c.NAMES):
            r1,c1=e.tasks(hats[:,j,m])
            dr,dc=r1-r0,c1-c0
            errors[:,j,m]=np.column_stack((rms(dr),rms(dc)))
            lr,lc=np.mean((dr/e.TR)**2),np.mean((dc/e.TC)**2)
            stats=dict(L=loss[:,j,m].mean(),L_r=lr,L_C=lc,rmse_r=rms(dr,None),rmse_C=rms(dc,None),
                       P95_abs_C=np.quantile(abs(dc),.95),P95_entity_max_C=np.quantile(abs(dc).max(1),.95),
                       pareto=WEIGHTS*lr+(1-WEIGHTS)*lc,bytes=budget(m,b,f),basins={})
            for basin in sorted(set(basins)):
                mask=basins==basin
                stats["basins"][basin]=dict(n=mask.sum(),L=loss[mask,j,m].mean(),
                         rmse_r=rms(dr[mask],None),rmse_C=rms(dc[mask],None))
            table[b][name]=stats
            for i,row in enumerate(rows):
                row[f"L_{b}_{m}"]=loss[i,j,m]
                row[f"r_{b}_{m}"],row[f"C_{b}_{m}"]=errors[i,j,m]
                if m==11:
                    row[f"g_{b}"],row[f"template_{b}"]=results[i]["packets"][12*j+m][8:10]
    front={}
    for b,methods in table.items():
        a=np.stack([s["pareto"] for s in methods.values()])
        front[b]=dict(best=[c.NAMES[k] for k in a.argmin(0)],risk=a.min(0))
    return table,loss,errors,front

def controls(phy,rows,loss,errors):
    r=phy["rank"]
    sigma=phy["sigma_C_inst"]
    gain=errors[:,1,2,1]-errors[:,1,9,1]
    adaptive=errors[:,1,9,1]-errors[:,1,11,1]
    stats=dict(I1=dict(lambdas=LAM,max_drift=phy["I1_drift"].max(),mean_C_change=phy["I1_change"].mean(0),
                     mean_lower_bound=phy["I1_bound"].mean(),mean_B01_B02_pair_error=phy["I1_errors"].mean(0),
                     min_slack=(phy["I1_errors"]-phy["I1_bound"][:,None,None]).min(),projected_layers=phy["I1_projection"].sum()),
               I2=dict(mean_spectrum_top40=phy["sv"].mean(0)[:40],mean_spectrum=phy["sv"].mean(0),
                      unit_mean_spectrum=phy["unit"].mean(0),rank_min_median_max=np.percentile(r,[0,50,100]),
                      rank_mean=r.mean(),mean_band_counts=phy["bands"].mean(0),
                      rank_histogram={str(k):int((r==k).sum()) for k in np.unique(r)},
                      noise_rank_min_max=np.percentile(phy["noise_rank"],[0,100]),
                      max_drift=phy["drift"].max(),max_fd_relative=phy["fd"].max()),
               I3=dict(max_multiset_drift=phy["I3_multiset_max"].max(),median_C_change=np.median(phy["I3_change"])),
               N1=dict(max_abs=phy["N1_abs"].max(),max_spice_gain=phy["N1_gain"].max()),
               N2=dict(draws_per_entity=128,median_MC_over_propagated_C=np.median(phy["N2_C"]/sigma),
                      median_MC_over_propagated_r=np.median(phy["N2_r"]/phy["sigma_r_inst"]),
                      median_MC_gain_over_noise_C1_C3=np.median(phy["N2_delta"]/sigma[:,None],0),
                      median_gain_over_noise_C1_C3=[np.median(v/sigma) for v in (gain,adaptive)]),
               physics=dict(median_C_rms=np.median(phy["C_rms"]),median_sigma_C=np.median(sigma),
                      median_sigma_r=np.median(phy["sigma_r_inst"]),median_C_SNR=np.median(phy["C_rms"]/sigma),
                      median_C_gain_C1=np.median(gain),median_C_gain_C3=np.median(adaptive),
                      median_quadratic_remainder_L2=np.median(phy["quadratic_L2"])))
    for i,row in enumerate(rows):
        for key,v in phy.items():
            if v.ndim==1:
                row[key]=v[i]
        for j,k in enumerate(LAM):
            row[f"I1_{k}"]=phy["I1_change"][i,j]
        for j in range(3):
            row[f"I2_band_{j}"]=phy["bands"][i,j]
        for j in (0,1):
            row[f"N2_delta_{j}"]=phy["N2_delta"][i,j]
            for m in (0,1):
                row[f"I1_pair_{j}_{m}"]=phy["I1_errors"][i,j,m]
    stats["cases"]={}
    for label,i in (("low",phy["I1_bound"].argmin()),("high",phy["I1_bound"].argmax())):
        stats["cases"][label]=dict(wmo_id=rows[i]["wmo_id"],basin=rows[i]["basin"],
                  I1_RMS=phy["I1_change"][i,-1],sigma_C=sigma[i],C_rms=phy["C_rms"][i],
                  rank=r[i],L64=dict(zip(c.NAMES,loss[i,1])))
    return stats

def gates(summary):
    cert=p.CERT
    counts=cert["split_counts"]
    pairs=cert["pairwise_overlap_audit"]
    a=summary["N4"]
    th=summary["hypotheses"]
    phy=summary["physics"]
    passed=[
        sum(counts.values())>=600 and min(counts["dev_eval"],counts["holdout_locked"])>=165,
        len(pairs)==6 and not any(value for pair in pairs.values() for value in pair.values()),
        abs(summary["rho_check"]-1023.34306)<1e-5 and abs(summary["theta_check"]-36.89073)<5e-5,
        a["fixed_length"] and a["max_delta"]<1e-12 and a["pair_max_delta"]<1e-12,
        a["bits_flipped"]==a["rejected"]>0,
        phy["median_C_SNR"]>=5,
        summary["N2"]["median_gain_over_noise_C1_C3"][0]>=1,
        summary["N1"]["max_spice_gain"]<=1e-6,
        summary["I1"]["max_drift"]<1e-11 and summary["I1"]["min_slack"]>=-1e-12,
        th["C1"]["passed"],th["C2"]["passed"],th["C3"]["passed"],
        th["C3"]["delta_32"]>0,
        summary["channel"]["necessary"]["passed"],
        th["C4"]["passed"] and summary["N3"]["expected_G_rel"]<=0]
    summary["gates"]={f"K{i+1:02d}":"PASS" if flag else "TRIGGERED" for i,flag in enumerate(passed)}
    summary["gates"]["K16"]="NOT_RUN"
    summary["unlock_holdout"]=bool(all(passed[:11]) and (all(passed[11:13]) or all(passed[13:])) and summary["gates"]["K16"]=="PASS")

def report():
    f,training,receipt,data=replay()
    audit_file=p.CACHE/"audit.json"
    if not audit_file.exists() or json.loads(audit_file.read_text())["evaluation_sha256"] != receipt["sha256"]:
        save(audit_file,audit())
    a=json.loads(audit_file.read_text())
    assert a["evaluation_sha256"]==receipt["sha256"]
    p.OUT.mkdir(exist_ok=True)
    rows=[{k:r[k] for k in ("wmo_id","rel_nc_file","sha256","basin")} for r in p.manifest()["dev_eval"]]
    results=data["results"]
    physics={k:np.stack([r["physics"][k] for r in results]) for k in results[0]["physics"]}
    table,loss,errors,front=main_table(data["y"],results,f,rows)
    stats=controls(physics,rows,loss,errors)
    idx=np.random.default_rng(p.SEED).integers(len(rows),size=(NBOOT,len(rows)))
    policy,C4,N3=ledger(np.stack([r["states"] for r in results]),f,idx,rows)
    L=loss[:,1]
    best=np.minimum(L[:,7],L[:,3])
    th={"C1":inference(L[:,2],L[:,9],.05,.2,idx),
        "C2":inference(best,L[:,11],.02,.08,idx),
        "C3":inference(L[:,9],L[:,11],.02,.05,idx),"C4":C4}
    th["C2"]["B09"]=inference(best,L[:,9],.02,.08,idx)
    th["C2"]["passed"]=th["C2"]["passed"] and th["C2"]["B09"]["passed"]
    th["C3"]["delta_32"]=(loss[:,0,9]-loss[:,0,11]).mean()
    th["C3"]["passed"]=th["C3"]["passed"] and th["C3"]["delta_32"]>0
    summary=dict(experiment="R014-EXP1",split_counts=p.CERT["split_counts"],pool_evidence="public certificate + pinned open manifest",
        seed=p.SEED,bootstrap=NBOOT,alpha=ALPHA,units="kg m^-3",rho_check=e.rho(35,25),
        theta_check=e.theta(40,40,10000),freeze=training,evaluation=receipt,methods=table,
        pareto_w_r=WEIGHTS,pareto_envelope=front,channel=policy,hypotheses=th,N3=N3,N4=a,**stats)
    gates(summary)
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    raw=gzip.compress(buf.getvalue().encode(),compresslevel=9,mtime=0)
    assert len(raw)<500000,len(raw)
    summary["csv_bytes"]=len(raw)
    (p.OUT/"per_entity_dev_eval.csv.gz").write_bytes(raw)
    save(p.OUT/"dev_summary.json",summary)
    compare_summary(a)
    privacy()
    print("B method L RMSE_r RMSE_C P95_abs_C")
    for b,methods in table.items():
        for name,v in methods.items():
            print(b,name,*[f"{v[k]:.9g}" for k in ("L","rmse_r","rmse_C","P95_abs_C")])
    print(json.dumps(dict(**th,**summary["gates"],unlock_holdout=summary["unlock_holdout"]),default=native,indent=2))

if __name__=="__main__":
    report()
