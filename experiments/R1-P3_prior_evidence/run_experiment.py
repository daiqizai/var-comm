"""Run with frozen_visual_py310/bin/python -B run_experiment.py [--confirm]."""
import sys
sys.dont_write_bytecode=True
import runtime
import argparse, json, time, subprocess, hashlib
import numpy as np
import pandas as pd
from scipy.special import expit
from statistics_p3 import evaluate,features,R
from sender import allocate,sender_metrics
from diagnostics import axes_audit,raw_regression

def primitives(raw,score,name):
    seeds=raw['seeds']
    n=len(seeds)
    i,f,k,m=np.indices((n,2,3,5)).reshape(4,-1)
    j=1+3*f+k
    gamma=raw['gamma'][seeds[i]%6,k]
    norm=raw['norm'][i].astype(float)
    df=pd.DataFrame(dict(receiver_id=name,seed=seeds[i],domain=seeds[i]%6,
                         split=np.where(i<60,'fit','confirm' if n==140 else 'val'),
                         fact=f,k=k,m=m,gamma=gamma,latent_distance_sq=norm,
                         bayes_strength=gamma*norm/(2*(1-gamma)),raw=score[i,j,m],
                         raw_zero=score[i,0,m]))
    # Offline channel audit only. Neither decoder nor sender reads these columns.
    g=raw['gamma'][seeds%6][:,None,:,None]
    pair=raw['z'].reshape(n,2,-1).astype(float)
    y=raw['y'][:,1:].reshape(n,2,3,-1)
    residual=y-np.sqrt(g)*pair.mean(1)[:,None,None,:]
    diff=(pair[:,1]-pair[:,0])[:,None,None,:]
    llr=(np.sqrt(g)*diff*residual/(1-g)).sum(-1)
    df['observed_pair_lambda']=(llr[:,1]-llr[:,0])[i,k]/2
    df['oracle_pair_midpoint']=llr.mean(1)[i,k]
    df['oracle_channel_llr']=llr[i,f,k]
    if name=='SD15':
        errors=raw['errors']
        for b in [0,1]:
            for step in range(8):
                df[f'sse_{b}_{150+100*step}']=errors[i,j,m,b,step]
                df[f'zero_sse_{b}_{150+100*step}']=errors[i,0,m,b,step]
    return df

def analyze(df):
    n=len(df)//30
    seeds=df.seed.values[::30]
    u=df.raw.values.reshape(n,6,5)
    score=np.concatenate([df.raw_zero.values.reshape(n,6,5)[:,:1],u],axis=1)
    a,t,cal=features(score,seeds)
    df['a']=np.repeat(a[:,None,:],6,axis=1).ravel()
    df['t']=np.repeat(t.ravel(),5)
    df['receiver']=cal['intercept']+cal['gain']*df.raw
    df['no_send']=cal['intercept']+cal['gain']*df.raw_zero
    df['response_p']=expit(df.receiver)
    factual,_=evaluate(df,'fact','factual_')
    response,co=evaluate(df,'response_p','response_')
    cut=allocate(df,co)
    sender=sender_metrics(df)
    sender['s_cutpoints']=cut
    return dict(calibration=cal,factual=factual,response=response,sender=sender,
                raw_projection=raw_regression(df),axis_checks=axes_audit(df))

def difference(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max(difference(a[k],b[k]) for k in a)
    if isinstance(a,list):
        assert len(a)==len(b)
        return max([0.]+[difference(x,y) for x,y in zip(a,b)])
    if isinstance(a,str):
        assert a==b
        return 0.
    return abs(float(a)-float(b))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--confirm',action='store_true',help='Phase 5 only, uses separate output folder')
    parser.add_argument('--reuse',action='store_true',help='Reuse a complete local frozen forward pass')
    args=parser.parse_args()
    out=runtime.ROOT
    if args.confirm:
        out=out/'phase5'
        out.mkdir(exist_ok=True)
    path='confirm_raw.npz' if args.confirm else 'raw.npz'
    if not args.reuse:
        subprocess.run([sys.executable,'-Bu','measure.py']+(['--confirm'] if args.confirm else []),check=True,timeout=460)
    start=time.monotonic()
    raw=dict(np.load(path))
    fit=set(range(1000,1060))
    val=set(range(2000,2060))
    locked=set(range(10000,10080))
    assert list(raw['seeds'])==sorted(fit)+sorted(locked if args.confirm else val)
    assert not (fit&val or fit&locked or val&locked)
    from scenes import check_scenes
    scenes=check_scenes(raw["seeds"])
    from control import learned
    errors=raw['errors']
    sd=(errors[:,:,:,0]-errors[:,:,:,1]).mean(-1)
    data={'SD15':sd,'MLP':learned(raw)}
    tables=[]
    results={}
    for name,score in data.items():
        df=primitives(raw,score,name)
        results[name]=analyze(df)
        tables.append(df)
        print(name,'analyzed',time.monotonic()-start,flush=True)
    csv=out/'per_template_results.csv'
    pd.concat(tables).to_csv(csv,index=False)
    reloaded=pd.read_csv(csv,float_precision='round_trip')
    diff=0.
    for name in data:
        df=reloaded.loc[reloaded.receiver_id==name].reset_index(drop=True)
        if name=='SD15':
            for prefix,col in [('','raw'),('zero_','raw_zero')]:
                def block(b):
                    return df[[f'{prefix}sse_{b}_{j}' for j in range(150,851,100)]].to_numpy().copy(order='C')
                recomputed=(block(0)-block(1)).mean(1)
                diff=max(diff,abs(recomputed-df[col].values).max())
        original=df.copy()
        again=analyze(df)
        diff=max(diff,difference(results[name],again))
        for col in df.select_dtypes('number'):
            assert df[col].isna().equals(original[col].isna())
            diff=max(diff,(df[col]-original[col]).abs().fillna(0).max())
        print(name,'verified',time.monotonic()-start,flush=True)
    assert diff<1e-12
    resources={k:float(raw[k]) for k in ['seconds','allocated_GiB','reserved_GiB','free_MiB','sample_ms']}
    resources['GPU']=3
    resources['analysis_seconds']=time.monotonic()-start
    resources['forward_examples']=int(errors.size)
    sanity=dict(render_audit=scenes,fit_val_overlap=len(fit&val),fit_confirm_overlap=len(fit&locked),val_confirm_overlap=len(val&locked),
                actual_seeds=raw['seeds'].tolist(),confirm_executed=args.confirm,fp16_vae_clip_unet_pass=True,
                resources=resources,shared_epsilon=True,steps=list(range(150,851,100)),gamma=raw['gamma'].tolist(),
                bayes_expected={split:group.groupby('k').bayes_strength.mean().tolist()
                                for split,group in tables[0].groupby('split')},
                measured_axis_checks={k:v['axis_checks'] for k,v in results.items()},
                prompts=raw['prompts'].tolist(),
                axes={k:v['calibration'] for k,v in results.items()},max_abs_diff=diff,
                csv_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
                recomputed='Raw SD contrasts including pure noise, all calibrated axes, predictions, allocations, summary estimates and intervals from CSV',
                rows=len(reloaded))
    results['gates']={name:dict(
        factual_NLL_and_identification=results[name]['factual']['gates']['joint'],
        receiver_response_NLL_and_identification=results[name]['response']['gates']['joint'],
        sender=results[name]['sender']['gates']['joint'],
        both_claims=bool(results[name]['factual']['gates']['joint'] and
                         results[name]['response']['gates']['joint'] and
                         results[name]['sender']['gates']['joint'])) for name in data}
    results.update(resources=resources,resamples=R,split='confirm' if args.confirm else 'val')
    for file,obj in [('sanity_check',sanity),('summary',results)]:
        (out/(file+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    print('finished',resources)
if __name__=='__main__': main()
