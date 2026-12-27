"""Subject-paired inference and stratified geometric diagnostic."""
import csv, json
import numpy as np

def gain(ours,other,draw):
    ours,other=np.asarray(ours),np.asarray(other)
    boot=1-ours[draw].mean(1)/other[draw].mean(1)
    low,high,lcb=np.quantile(boot,[.025,.975,.00625])
    return dict(G=1-ours.mean()/other.mean(),CI95=[low,high],LCB99_375=lcb,
                mean_subject_G=np.mean(1-ours/other),bootstrap_mean=boot.mean(),
                passes_10pct=bool(lcb>.1))

def geometry(out,tri,draw):
    boundaries=[0,.1,.25,.5,1.,np.pi]
    rows=[];summary={}
    for bins in (10,20):
        subjects=[];counts=[]
        for g in tri:
            a,b,c,phi,ds,dj,bs,bj=g.T
            cols=np.column_stack([g,ds-dj,bs-bj])
            xyz=np.clip((g[:,:3]*bins).astype(int),0,bins-1)
            sid=xyz@np.array([bins*bins,bins,1])
            pid=np.searchsorted(boundaries[1:-1],phi,side='right')
            # Within subject and (a,b,c) bin, subtract the matched mean.
            _,inv=np.unique(sid,return_inverse=True)
            def centered(v):
                return v-(np.bincount(inv,weights=v)/np.bincount(inv))[inv]
            h=centered(phi)
            subjects.append([h@centered(z)/(h@h) for z in (ds-dj,bs-bj)])
            counts.append(len(np.unique(sid)))
        flat=tri.reshape(-1,8)
        vals=np.column_stack([flat,flat[:,4]-flat[:,5],flat[:,6]-flat[:,7]])
        xyz=np.clip((flat[:,:3]*bins).astype(int),0,bins-1)
        pid=np.searchsorted(boundaries[1:-1],flat[:,3],side='right')
        keys=np.column_stack([xyz,pid])
        keys,inv,num=np.unique(keys,axis=0,return_inverse=True,return_counts=True)
        sums=np.zeros((len(keys),vals.shape[1]))
        np.add.at(sums,inv,vals)
        means=sums/num[:,None]
        lookup={tuple(key):(mean,n) for key,mean,n in zip(keys,means,num)}
        matched=[]
        for p in range(4):
            delta=[];w=[]
            for (i,j,k,q),(mean,n) in lookup.items():
                if q!=p or n<5 or (i,j,k,p+1) not in lookup:continue
                nxt,m=lookup[i,j,k,p+1]
                if m<5:continue
                delta.append(nxt[-2:]-mean[-2:]);w.append(min(m,n))
            d=np.average(delta,weights=w,axis=0) if w else [None,None]
            matched.append(dict(lower_bin=p,strata=len(w),matched_count=int(sum(w)),
                                residual_gain_change=d[0],byte_gain_change=d[1]))
        for (i,j,k,q),(mean,n) in lookup.items():
            rows.append([1/bins,i/bins,j/bins,k/bins,q,boundaries[q],boundaries[q+1],n,*mean])
        subjects=np.array(subjects)
        diag={}
        for l,key in enumerate(('residual','byte')):
            slopes=subjects[:,l]
            diag[key]=dict(mean_slope_per_rad=slopes.mean(),
                           CI95=np.quantile(slopes[draw].mean(1),[.025,.975]).tolist(),
                           negative_subjects=int((slopes<0).sum()),
                           decreasing_all_matched_steps=all(v[key+'_gain_change'] is not None
                               and v[key+'_gain_change']<0 for v in matched))
        summary[str(1/bins)]=dict(adjacent=matched,within_subject=diag)
    with (out/'bargmann_holonomy_strata.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['abc_bin_width','a_low','b_low','c_low','phi_bin','phi_low','phi_high','n',
            'mean_a','mean_b','mean_c','mean_abs_phi','single_D','joint_D','single_zstd_bytes',
            'joint_zstd_bytes','residual_gain','byte_gain'])
        writer.writerows(rows)
    return dict(triangles=len(flat),gain_definition='single minus joint',stratified=summary)

def summarize(out,tri):
    checks=json.loads((out/'engineering_checks.json').read_text())
    with (out/'per_subject_metrics.csv').open() as f:
        rows=list(csv.DictReader(f))
    keys=['op_err_Ep','rand_filter_err','bipolar_highfreq_err','agg_coherence_err',
          'pre_quant_resid_energy','mean_used_payload_bytes']
    table={}
    for row in rows:
        group=(row['scheme'],int(row['budget_packets']),float(row['erase_p']))
        subj=table.setdefault(group,{}).setdefault(row['method'],{})
        assert row['subject_id'] not in subj
        subj[row['subject_id']]=[float(row[k]) for k in keys]
    ids=sorted({r['subject_id'] for r in rows})
    assert len(ids)==checks['dev_cal'] and len(table)==20
    ns=len(ids)
    draw=np.random.default_rng(60603).integers(ns,size=(50000,ns))
    proposal='Phase_Pancharatnam'
    primary=('fixed',32,.1)
    results={};ep={}
    for key,methods in table.items():
        scheme,n,p=key
        assert len(methods)==(6 if scheme=='short' else 19)
        arr={m:np.array([subjects[i] for i in ids]) for m,subjects in methods.items()}
        ep[key]={k:v[:,0] for k,v in arr.items()}
        stats={m:dict(zip(keys,x.mean(0))) for m,x in arr.items()}
        if scheme!='short':
            for m in methods:
                if m!=proposal:stats[m]['proposal_vs_method']=gain(ep[key][proposal],ep[key][m],draw)
        results[f'{scheme}_{n}_{p:g}']=stats
    main=results['fixed_32_0.1']
    primary_ep=ep[primary]
    def label(b,phase):
        return ('' if b=='KLT' else b+'_')+'Phase_'+phase
    factorial={}
    for b in ['Identity','DCT','Graph','KLT']:
        base,causal,pan=[label(b,ph) for ph in ('Zero','CausalMaxElectrode','Pancharatnam')]
        factorial[b]=dict(Ep={m:primary_ep[m].mean() for m in (base,causal,pan)},
                          Pan_vs_Zero=gain(primary_ep[pan],primary_ep[base],draw),
                          Pan_vs_CausalMax=gain(primary_ep[pan],primary_ep[causal],draw))
    t=checks['train_tuning']
    best=min(factorial,key=lambda b:t['mean_Ep'][label(b,'Zero')][t['k_grid'].index(13)])
    net=factorial[best]['Pan_vs_Zero']['G']
    causal_net=factorial[best]['Pan_vs_CausalMax']['G']
    failed=[m for m in main if m!=proposal and not main[m]['proposal_vs_method']['passes_10pct']]
    short={}
    for p in (0.,.05,.1,.2):
        sub=ep['short',1,p];winner=min(sub,key=lambda m:sub[m].mean())
        ref=ep['fixed',32,p][proposal]
        short[str(p)]=dict(best_short=winner,short_Ep=sub[winner].mean(),main_Ep=ref.mean(),
                           ratio_short_over_main=sub[winner].mean()/ref.mean(),
                           main_vs_short=gain(ref,sub[winner],draw))
    decision=(not failed and net>=.03 and checks['fano']['exceeds_8192']
              and short['0.1']['short_Ep']>short['0.1']['main_Ep'])
    summary=dict(go_decision=bool(decision),proposal=proposal,primary='fixed_32_0.1',
            subjects=ids,rows=len(rows),bootstrap=dict(reps=50000,seed=60603,unit='subject',
            statistic='1 - ratio of subject means',lower_quantile=.00625,CI95_quantiles=[.025,.975]),
            gates=dict(IUT_failed=failed,all_others_over_10pct=not failed,
                       best_basis_train_Zero=best,net_vs_zero=net,net_vs_causalmax=causal_net,
                       net_vs_zero_ge_3pct=bool(net>=.03),net_vs_causalmax_ge_3pct=bool(causal_net>=.03)),
            short_code=short,checks=checks,factorial=factorial,primary_methods=main,
            bargmann=geometry(out,tri,draw),grid=results)
    (out/'dev_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print('go_decision',decision,flush=True)
