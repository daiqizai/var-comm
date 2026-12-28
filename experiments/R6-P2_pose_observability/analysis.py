import guard
from common import *
import pandas as pd
R=Path('results')

def read(stem):
    df=pd.read_csv(R/(stem+'.csv'),float_precision='round_trip')
    assert not df.isna().any().any() and np.isfinite(df.select_dtypes(include='number')).all().all()
    return df

def gain(a,b):
    return 100*(1-b/a)

def stage_a():
    x=read('stage_a_instances')
    assert (x.fwd+x.rev==x.budget).all() and (x.fwd==6+16*x.points+x.depth_bits).all()
    assert len(x)==1260000 and x.instance.nunique()==10000
    key=['unit','budget','method','b']
    assert (x.groupby(key).instance.nunique()==10000).all()
    avg=np.sqrt(x.groupby(key).risk_cm2.mean()).rename('rmse_cm').reset_index()
    q=avg.pivot(index=['budget','method','b'],columns='unit',values='rmse_cm')
    g=q.copy()
    for B in BUDGETS:
        g.loc[B,:]=gain(q.loc[(B,SOURCE,0)].values,q.loc[B].values)
    theta=read('stage_a_theta_sweep')
    fits={}
    for u,sub in theta.groupby('unit'):
        slope,offset=np.polyfit(sub.cos2,sub.projected,1)
        fits[u]=dict(slope=slope,offset=offset,r2=1-((sub.projected-slope*sub.cos2-offset)**2).sum()/((sub.projected-sub.projected.mean())**2).sum())
    byreg=np.sqrt(x.groupby(['regime']+key).risk_cm2.mean()).rename('rmse_cm').reset_index()
    dump('stage_a_summary',dict(instances=10000,orientation=fits,metrics=avg.to_dict('records'),
         regime_metrics=byreg.to_dict('records'),g9_max_change_pp=(g.m-g.cm).abs().max()))
