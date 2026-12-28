import guard
import hashlib
import json
import numpy as np
import pandas as pd


def read(name):
    return json.loads((guard.OUT/(name+'.json')).read_text(),parse_constant=lambda v:1/0)


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=3e-8,atol=2e-9)


def csv(name):
    t = pd.read_csv(guard.OUT/(name+'.csv'))
    assert not t.isna().any().any() and np.isfinite(t.select_dtypes('number')).all().all()
    return t


def check_a():
    data = csv('stage_a_per_image')
    keys = ['codec','a','split','d','k']
    data['split'] = np.where(data.image<64,'fit','test')
    assert len(data)==147456 and not data.duplicated(['image']+keys).any()
    means = data.groupby(keys).mean(numeric_only=True).drop(columns='image')
    stored = csv('stage_a_dk_table').set_index(keys).sort_index()
    close(means,stored)
    summary = read('stage_a_summary')
    # Independent design-matrix OLS, omitting the last column indicator.
    d,k = np.indices((32,8)).reshape(2,-1)
    phi = (d-k)*np.pi/4
    design = np.column_stack([np.eye(32)[d],np.eye(8)[k,:7],np.cos(phi),np.sin(phi)])
    for (codec,a),group in stored.groupby(level=[0,1]):
        key = codec+str(a)
        fit = group.xs('fit',level=2)
        test = group.xs('test',level=2) if len(group)>256 else fit
        for dec in ['raft','zncc']:
            row = summary[key][dec]
            y,t = fit[dec].values,test[dec].values
            coeff = np.linalg.lstsq(design,y,rcond=None)[0]
            close(coeff[-2:],[row['c'],row['s']])
            close(2*np.linalg.norm(coeff[-2:])/y.mean(),row['modulation'])
            close(t.mean(),row['mean'])
            optimum = t.reshape(32,8).argmin(1)
            assert (np.abs((optimum-np.arange(32)+4)%8-4)<=1).sum()==row['tracks']
            if codec=='identity':
                continue
            base = design[:,:-2]@coeff[:-2]
            close(1-np.mean((t-design@coeff)**2)/np.var(t-base),row['r2'])
            def center(x):
                z = design[:,:-2]
                return x-z@np.linalg.lstsq(z,x,rcond=None)[0]
            for col in ('lin','cov'):
                x = center(fit[col].values)
                pred = center(test[col].values)*(x@(y-base))/(x@x)
                close(1-np.mean((t-base-pred)**2)/np.var(t-base),row[col])
        for col,val in summary[key]['mono_k'].items():
            close(group.groupby(level='k')[col].mean(),val)
    return len(data)


def check_bc(task):
    t = csv('stage_'+task.lower()+'_per_crop')
    summary = read('stage_bc_summary')[task]
    specs = read('allocation')
    real = task=='C'
    assert len(t)==(64 if real else 1024)*19*3
    keys = ['rate','codec','decoder']
    assert not t.duplicated(keys+['crop']).any()
    if real:
        assert t.scene_id.nunique()==8 and t.nocc_n.min()>=.6*120*57
        assert (t.off%8==0).all()
    else:
        assert t.scene_id.nunique()==128 and t.d.value_counts().nunique()==1
    indexed = t.groupby(keys)
    scene_keys = keys+['scene_id']
    sums = t.groupby(scene_keys).sum(numeric_only=True)
    scene = pd.DataFrame(index=sums.index)
    for reg in (['nocc','texture','boundary'] if real else ['nocc']):
        for mode in ('raw','cal'):
            pre = reg+'_'+mode+'_'
            for s,v in [('sse','mse'),('bad','bad2')]+([('inv','inverse_mse')] if real else []):
                scene[pre+v] = sums[pre+s]/sums[reg+'_n']
    if real:
        raw = csv('stage_c_per_scene').set_index(scene_keys).sort_index()
        close(scene,raw[scene.columns])
        assert len(raw)==456
    avg = scene.groupby(level=keys).mean()
    close(avg,pd.DataFrame(summary['metrics']).set_index(keys).sort_index()[avg.columns])
    quality = pd.DataFrame(summary['quality']).set_index(keys[:2]).sort_index()
    close(t.groupby(keys[:2])[quality.columns].mean(),quality)
    for item in summary['checks']:
        cand = quality.loc[(item['rate'],'Indep-PhaseAware-Deployable')]
        comp = quality.loc[(item['rate'],item['baseline'])]
        for name in quality.columns:
            close(item[name],cand[name]-comp[name] if 'lpips' in name else cand[name]/comp[name]-1)
    for _,part in indexed:
        fields = ['n','sx','sy','sxx','sxy']
        other = part[fields].sum()-part.groupby('scene_id')[fields].transform('sum')
        n,x,y,xx,xy = other.values.T
        slope = (n*xy-x*y)/(n*xx-x*x)
        close(part.slope,slope)
        close(part.bias,(y-slope*x)/n)
    for rate,comp in summary['gains'].items():
        entry = specs[task+rate]
        for i,(name,row) in enumerate(entry['codecs'].items()):
            assert sum(row['bits'].values())==int(rate)
            path = guard.CACHE/f'{task}{rate}_{i}.npz'
            with np.load(path) as data:
                wire = data['wire']
                assert wire.shape==(64 if real else 1024,int(rate)//8)
                assert hashlib.sha256(wire.tobytes()).hexdigest()==row['packet_sha256']
                for field in data:
                    assert np.isfinite(data[field]).all()
        def vector(triple):
            name,d,m = triple
            return scene.loc[(int(rate),name,d),'nocc_'+m+'_mse'].to_numpy()
        a,b = vector(comp['candidate']),vector(comp['baseline'])
        close(a.mean(),comp['mean_candidate'])
        close(b.mean(),comp['mean_baseline'])
        if real:
            close(1-a/b,comp['scene_gains'])
            close(1-a.mean()/b.mean(),comp['gain'])
            ids = np.random.default_rng(61).choice(8,size=(10000,8),replace=True)
            close(np.quantile(1-a[ids].sum(1)/b[ids].sum(1),[.025,.975]),comp['ci'])
    return len(t)


if __name__=='__main__':
    summary = dict(a_rows=check_a(),b_rows=check_bc('B'),c_rows=check_bc('C'))
    log = read('gpu_runtime')
    assert read('holdout_guard_log')['blocked_attempts']==guard.blocked==0
    assert log['seconds']<=720 and max(v['peak_reserved_MiB'] for v in log['runs'])<=4096
    assert max(next(r['q_max_abs'] for r in log['runs'] if 'q_max_abs' in r))<1.e-4
    close(sum(v['seconds'] for v in log['runs']),log['seconds'])
    assert len(read('gate_verdict')['gates'])==8
    summary.update(finite=True,packet_hashes=36,calibration='checked',bootstrap='checked',
                   csv_reconstruction='checked',blocked_attempts=0,seconds=log['seconds'])
    guard.dump('verification.json',summary)
    print(summary)
