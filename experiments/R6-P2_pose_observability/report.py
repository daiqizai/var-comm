import guard
from analysis_b import *

def get(name):
    return json.loads((R/(name+'.json')).read_text())

def fmt(x):
    if x is None:
        return 'undefined'
    if isinstance(x,float):
        return f'{x:.3f}'
    return str(x)

def table(header,rows):
    lines=['| '+' | '.join(header)+' |','|'+'---|'*len(header)]
    lines.extend('| '+' | '.join(map(fmt,r))+' |' for r in rows)
    return '\n'.join(lines)

def triple(x):
    return ' / '.join(fmt(i) for i in x)

def report():
    a=get('stage_a_summary')
    g=get('gate_verdict')
    b=get('stage_b_summary')
    x=read('stage_b_episodes').query("unit=='m'")
    y=read('stage_b_fixed_source_intervention').query("unit=='m'")
    primary=[z for z in g['tests'] if z['method']==U and z['b']==12]
    def values(k):
        return triple(z[k] for z in primary)
    verdicts=[
        ('Controlled projection R² ≥ 0.90',fmt(a['orientation']['m']['r2'])),
        ('Oracle gain over SourceOpt ≥ 15%',values('oracle_gain')),
        ('≥ 60% of positive oracle MSE reduction',values('risk_recovered_pct')),
        ('≥ 10% RMSE gain in at least two budgets',values('gain')),
        ('≥ 70% removed and positive fixed-source gain','removed '+values('removed_pct')+'%, fixed '+values('fixed_gain')+'%'),
        ('Within 2% with lower complexity or ≥ 3% better','gain vs matched book '+values('gain_policy')+'%'),
        ('At least four trajectory wins',values('wins')),
        ('Rotation ≤ +3% and failure ≤ +1 pp',values('rot_change_pct')+'% and '+values('failure_change_pp')+' pp'),
        ('95% lower bound > 3%',triple(z['ci95'][0] for z in primary)),
        ('Maximum unit shift < 1 pp',f"A {g['stage_a_max_pp']:.9g}, B {g['stage_b_max_pp']:.9g} pp")]
    gates=table(['Gate','Threshold','Observed at 256 / 512 / 1,024 bits','Verdict'],
                [(f'P2-G{i}',name,val,g['gates'][f'P2-G{i}']) for i,(name,val) in enumerate(verdicts)])
    cells=table(['Bits',*[f'G{i}' for i in range(1,9)]],
                [[B,*g['primary_by_budget'][str(B)].values()] for B in BUDGETS])
    def errors(records,filters=None):
        t=pd.DataFrame(records)
        t=t[(t.unit=='m')&~t.method.str.endswith('duplex')]
        if filters:
            t=t[t.method.isin(filters)]
        wide=t.pivot(index=['method','b'],columns='budget',values='rmse_cm')
        return table(['Method','Index bits','256','512','1,024'],
                     [[name,rate,*v] for (name,rate),v in wide.iterrows()])
    theta=read('stage_a_theta_sweep').query("unit=='m'")
    tref=table(['Angle','cos²','Projected information','Sample RMSE (cm)','Posterior RMS (cm)'],theta.drop(columns=['unit','budget','rev','fwd','points']).values)
    reg=pd.DataFrame(a['regime_metrics']).query("unit=='m' and budget==256")
    byreg=table(['Stage A regime, 256 bits','SourceOpt','Oracle','V12','U12','Policy12'],[
        [key,*[q.loc[(q.method==n)&(q.b==r),'rmse_cm'].item() for n,r in [(SOURCE,0),(ORACLE,0),(V,12),(U,12),(POL,12)]]]
        for key,q in reg.groupby('regime')])
    per=read('stage_b_per_trajectory').query("unit=='m' and regime=='primary'")
    detailed=[]
    for (B,name),q in per.groupby(['budget','trajectory']):
        mm=q.set_index(['method','b'])
        lookup=lambda n,k=0:mm.loc[(n,k),'rmse_cm']
        ref=next(z['reference'] for z in primary if z['budget']==B)
        detailed.append([B,name.split('freiburg')[1],*[lookup(n) for n in BASE],
                         *[lookup(n,12) for n in (V,U,POL)],gain(lookup(ref),lookup(U,12))])
    trajectories=table(['Bits','Held-out','Uniform','SourceOpt','Shared = oracle','V12','U12','Policy12','U12 gain %'],detailed)
    final=table(['Bits','Best zero','U12 gain %','95% paired interval %','Shuffled gain %','Fixed gain %','Vs best policy %'],
         [(z['budget'],z['reference'],z['gain'],triple(z['ci95']),z['shuffled_gain'],z['fixed_gain'],z['gain_best_policy']) for z in primary])
    met=pd.DataFrame(b['primary']).query("unit=='m'")
    secondary=table(['Bits','Method','Median cm','P90 cm','Rotation °','Fail %','Frozen %','Final matches'],
        [[u.budget,u.method+('-'+str(u.b) if u.b else ''),u.median_cm,u.p90_cm,u.rot_deg,100*u.failure,100*u.lost,u.inliers]
        for u in met.itertuples() if u.b==0 or (u.b==12 and u.method in [V,U,POL])])
    partitions=table(['Total','Index b','Forward','Reverse','Depth payload formula','Possible n'],
        [[B,r,B-c,c,f'{B-c-6} − 16n',f'{(B-c-6)//29+1}–{(B-c-6)//24}'] for B in BUDGETS for r,c in [(0,0),(6,8),(9,11),(12,14)]])
    d=read('stage_b_depth_precision').query('scale==1')
    depth=table(['Depth bits','Step mm','RMSE mm','Max mm'],[[k,5200/(2**k-1),np.sqrt(q.sse_mm2.sum()/q['count'].sum()),q.max_mm.max()] for k,q in d.groupby('bits')])
    duplex=table(['Total','Forward','Reserved reverse','Best zero cm','V gain %','U gain %'],
        [[z['budget'],z['fwd'],z['reverse_capacity'],z['best_zero'],z['gain'],u['gain']]
         for z,u in zip([v for v in b['duplex'] if v['method']==V],[v for v in b['duplex'] if v['method']==U])])
    layouts=[]
    for (B,n),q in x[x.method.isin(BASE)].groupby(['budget','method']):
        names=[f'{u.points}×{u.base_depth}+{u.refined}' for u in q.groupby('trajectory').first().itertuples()]
        layouts.append([B,n,*names])
    selected=table(['Bits','Zero FB','desk','desk2','room','xyz','office'],layouts)
    angles=[]
    fixed=y[(y.budget==256)&(y.method==U)&(y.b==12)]
    for name,q in fixed.groupby('trajectory'):
        contrasts=[]
        for axis in ('v','u'):
            v=q.sort_values(['burst','frame','variant'])[[axis+str(k) for k in range(6)]].to_numpy().reshape(-1,4,6)
            dots=(v@T(v))[:,np.triu_indices(4,1)[0],np.triu_indices(4,1)[1]]
            contrasts.append(np.median(np.rad2deg(np.arccos(np.clip(abs(dots),0,1)))))
        angles.append([name.split('freiburg')[1],*contrasts,q.groupby(['burst','frame']).code.nunique().mean()])
    intervention=table(['Trajectory','Median V angle °','Median U angle °','Mean distinct U12 codes of four'],angles)
    unit=[]
    for stage,records in [('A',a['metrics']),('B',b['primary']),('Fixed',b['fixed'])]:
        for B in BUDGETS:
            u=[]
            for length in ['m','cm']:
                t={(z['method'],z['b']):z['rmse_cm'] for z in records if z['budget']==B and z['unit']==length}
                ref=t[SOURCE,0] if stage=='A' else min(t[n,0] for n in BASE)
                u.append(gain(ref,t[U,12]))
            unit.append([stage,B,*u,f'{abs(u[1]-u[0]):.8g}'])
    invariance=table(['Stage','Budget','U12 gain m %','U12 gain cm %','Absolute Δ pp'],unit)
    pooled=x.drop_duplicates('episode')
    best=max(g['tests'],key=lambda z:z['gain'])
    winner=f"{best['method']} at {best['b']} index bits and {best['budget']} total bits"
    ae=errors(a['metrics'])
    be=errors(b['primary'])
    fe=errors(b['fixed'],[*BASE,U,V,POL,SH,SV])
    lines=Path('report_template.md').read_text().format_map(dict(locals(),
        gain12=values('gain'),headroom=values('oracle_gain'),history=g['best_vs_history'],
        policy6=values('gain_policy6'),max_gain=best['gain'],initial=np.sqrt((pooled.initial_cm**2).mean()),
        erasure=100*pooled.erasure.mean(),expected=100*pooled.expected_cov_rel_error.median(),
        nviol=get('holdout_guard_log')['violations']))
    Path('REPORT.md').write_text(lines)
    guard.record('report')

if __name__=='__main__':
    report()
