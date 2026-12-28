import guard
from analysis import *
from run_stage_b import optimize, FWDS

BASE=[UNIFORM,SOURCE,HIST]
DIRECTIONS=[(name,b) for name in (V,U) for b in RATES]
KEY=['unit','budget','method','b']

def metrics(x,by):
    return x.assign(t2=x.cm**2,r2=x.deg**2).groupby(by,sort=True).agg(
        count=('cm','size'),rmse_cm=('t2',lambda a:np.sqrt(a.mean())),
        rot_deg=('r2',lambda a:np.sqrt(a.mean())),median_cm=('cm','median'),
        p90_cm=('cm',lambda a:a.quantile(.9)),failure=('failure','mean'),
        lost=('lost','mean'),inliers=('inliers','mean'),mean_points=('points','mean'),
        fwd=('fwd','first'),rev=('rev','first'),idle=('idle','first')).reset_index()

def checks(df,fixed):
    assert len(df)==(600 if fixed else 300)*2*3*31
    assert not df.duplicated(['episode']+KEY).any()
    assert (df.groupby(KEY+['trajectory']).size()==(120 if fixed else 60)).all()
    assert df.trajectory.nunique()==5
    if fixed:
        gr=df.groupby(['unit','trajectory','burst','frame'])
        assert (gr.variant.nunique()==4).all() and (gr.initial_cm.nunique()==1).all()
        assert (gr.trace_t.nunique()==4).all()
    assert ((df.fwd+df.rev+df.idle)==df.budget).all()
    assert (df.fwd==6+df.points*(16+df.base_depth)+df.refined).all()
    assert df.base_depth.between(8,12).all() and (df.refined<df.points).all()
    fb=df.method.str.startswith('FB-')
    assert (df.rev==np.where(fb,df.b+2,0)).all()
    assert (df.idle==np.where(df.method.str.endswith('-duplex'),df.b+2,0)).all()
    assert ((df.code[fb]>=0)&(df.code[fb]<(2**df.b[fb]))).all()
    assert (df.failure==((df.cm>10)|(df.lost>0))).all()
    for a,b in [(V,SV),(U,SH)]:
        sub=df[df.method.isin([a,b])]
        for _,q in sub.groupby(['unit','trajectory','variant','budget','b']):
            # Variant zero in the fixed subset uses the whole primary shuffle.
            if fixed and q.variant.iloc[0]==0:
                continue
            assert np.array_equal(*[np.sort(q.code[q.method==name]) for name in (a,b)])
    pivot=df[df.method.isin([HIST,ORACLE])].pivot(index=['unit','budget','episode'],columns='method',values='cm')
    assert (pivot[HIST]==pivot[ORACLE]).all()

def stage_b():
    x=read('stage_b_episodes')
    y=read('stage_b_fixed_source_intervention')
    trials=read('stage_b_allocation_trials')
    checks(x,False)
    checks(y,True)
    assert len(trials)==2*300*5*sum(len(range((f-6)//29+1,(f-6)//24+1)) for f in FWDS)
    # Recompute the independent layout optimization directly from trials.
    for unit in ['m','cm']:
        t=trials[trials.unit==unit]
        for i,tr in enumerate(sorted(x.trajectory.unique())):
            opt=optimize(i,t)
            test=x[(x.trajectory==tr)&(x.unit==unit)]
            for (name,f),(design,n) in opt.items():
                a=test[(test.method==name+('' if f in BUDGETS else '-duplex'))&(test.fwd==f)]
                assert len(a)==60 and (a.points==n).all() and (a.design==design).all()
                z=t[(t.fold==i)&(t.design==design)&(t.fwd==f)&(t.n==n)]
                np.testing.assert_allclose(a.sort_values('episode').cm,z.sort_values('episode').cm,atol=1e-9)
    tables=[metrics(d,KEY) for d in [x,y]]
    per=pd.concat([metrics(d,KEY+['trajectory']).assign(regime=regime)
                   for d,regime in [(x,'primary'),(y,'fixed')]])
    per.to_csv(R/'stage_b_per_trajectory.csv',index=False)
    p=read('stage_b_per_trajectory')
    summary=dict(primary=tables[0].to_dict('records'),fixed=tables[1].to_dict('records'),
                 n_trajectories=5,primary_episodes=300,fixed_maps=600,bootstrap_draws=10000,
                 reference='Re-minimize pooled RMSE over Uniform, SourceOpt, SharedHist in each draw')
    a=json.loads((R/'stage_a_summary.json').read_text())
    gates={'G0':min(q['r2'] for q in a['orientation'].values())>=.90}
    shifts=[]
    alltests=[]
    # Six coordinates per axis plus two shared variance parameters. Policy
    # implementation stores prior plus two symmetric design matrices per entry.
    complexity={b:dict(direction=6*2**b+2,policy=63*2**b) for b in RATES}
    oracle_gains=[]
    duplex=[]
    for B in BUDGETS:
        def tab(df,u):
            return df[(df.unit==u)&(df.budget==B)].set_index(['method','b']).sort_index()
        met,fix=[tab(d,'m') for d in tables]
        def best(m):
            return min((m.loc[(name,0),'rmse_cm'],name) for name in BASE)
        best_rm,ref=best(met)
        for d in tables:
            m,cm=tab(d,'m'),tab(d,'cm')
            for name,b in DIRECTIONS:
                shifts.append(dict(budget=B,regime='fixed' if d is tables[1] else 'primary',
                    method=name,b=b,change_pp=abs(gain(best(m)[0],m.loc[(name,b),'rmse_cm'])-
                                                 gain(best(cm)[0],cm.loc[(name,b),'rmse_cm']))))
        base=met.loc[(ref,0)]
        src=met.loc[(SOURCE,0),'rmse_cm']
        oracle=met.loc[(ORACLE,0),'rmse_cm']
        oracle_gain=gain(src,oracle)
        oracle_gains.append(oracle_gain)
        # RMSE from paired whole-group draws. Each trajectory has equal count.
        pp=p[(p.budget==B)&(p.unit=='m')&(p.regime=='primary')]
        w=pp.pivot(index='trajectory',columns=['method','b'],values='rmse_cm')
        weights=np.random.default_rng(129).multinomial(5,[.2]*5,size=10000)/5
        bs=lambda name,b:np.sqrt(weights@(w[name,b].to_numpy()**2))
        ref_bs=np.min([bs(name,0) for name in BASE],axis=0)
        for name,b in DIRECTIONS:
            value=met.loc[(name,b)]
            err=value.rmse_cm
            g=gain(best_rm,err)
            fg=gain(best(fix)[0],fix.loc[(name,b),'rmse_cm'])
            neg=SV if name==V else SH
            shuffled_gain=gain(best_rm,met.loc[(neg,b),'rmse_cm'])
            reduction=100*(src**2-err**2)/(src**2-oracle**2) if src>oracle else None
            removed=100*(g-shuffled_gain)/g if g>0 else None
            policy_gain=gain(met.loc[(POL,b),'rmse_cm'],err)
            strongest=gain(min(met.loc[(POL,r),'rmse_cm'] for r in RATES),err)
            ci=np.quantile(gain(ref_bs,bs(name,b)),[.025,.975])
            rot=100*(value.rot_deg/base.rot_deg-1)
            fail=100*(value.failure-base.failure)
            wins=int((w[name,b]<w[ref,0]).sum())
            tests=dict(G1=oracle_gain>=15,G2=reduction is not None and reduction>=60,
                G3=g>=10,G4=removed is not None and removed>=70 and fg>0,
                G5=policy_gain>=3 or (policy_gain>=-2 and complexity[b]["direction"]<complexity[b]["policy"]),G6=wins>=4,G7=rot<=3 and fail<=1,G8=ci[0]>3)
            alltests.append(dict(method=name,b=b,budget=B,reference=ref,oracle_gain=oracle_gain,
                gain=g,gain_source=gain(src,err),gain_hist=gain(oracle,err),risk_recovered_pct=reduction,
                rmse_recovered_pct=100*(src-err)/(src-oracle) if src>oracle else None,
                fixed_gain=fg,shuffled_gain=shuffled_gain,removed_pct=removed,
                gain_policy=policy_gain,gain_best_policy=strongest,gain_policy6=gain(met.loc[(POL,6),'rmse_cm'],err),
                wins=wins,rot_change_pct=rot,failure_change_pp=fail,ci95=ci.tolist(),passes=tests))
            ref_d=min(met.loc[(n+'-duplex',b),'rmse_cm'] for n in BASE)
            duplex.append(dict(budget=B,b=b,method=name,fwd=B-b-2,reverse_capacity=b+2,
                               best_zero=ref_d,gain=gain(ref_d,err)))
    delta=max(q['change_pp'] for q in shifts)
    gates['G9']=max(delta,a['g9_max_change_pp'])<1
    # Per-cell outcomes are retained. Use two budgets for the cross-budget
    # headline, without mixing methods or rates between budgets.
    counts={}
    for name,b in DIRECTIONS:
        z=[t for t in alltests if t['method']==name and t['b']==b]
        counts[f'{name}-{b}']={k:sum(int(t['passes'][k]) for t in z) for k in z[0]['passes']}
    primary=counts[f'{U}-12']
    gates.update({k:c>=2 for k,c in primary.items()})
    verdict=dict(primary=U+'-12',decision='PASS' if all(gates.values()) else 'KILL',
        gates={'P2-'+k:'PASS' if v else 'FAIL' for k,v in sorted(gates.items())},
        aggregation='U12, two of three for cross-budget summary. G3 specifies this explicitly. Individual results below.',
        primary_by_budget={int(z['budget']):{k:'PASS' if v else 'FAIL' for k,v in z['passes'].items()}
                           for z in alltests if z['method']==U and z['b']==12},
        stored_scalars=complexity,pass_budget_counts=counts,tests=alltests,unit_check=shifts,stage_a_max_pp=a['g9_max_change_pp'],
        stage_b_max_pp=delta,oracle_gains=oracle_gains,
        best_vs_history=max(t['gain_hist'] for t in alltests),
        six_bit_policy_beats_every_direction=all(t['gain_policy6']<0 for t in alltests))
    summary.update(duplex=duplex)
    dump('stage_b_summary',summary)
    dump('gate_verdict',verdict)
    print(verdict['gates'],flush=True)

if __name__=='__main__':
    stage_a()
    stage_b()
    guard.record('verification')
