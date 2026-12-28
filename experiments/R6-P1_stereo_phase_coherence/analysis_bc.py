import guard
import json
import numpy as np
import pandas as pd

NAMES = ['Indep-Unaligned-PVQ','Indep-PhaseAware-Deployable','Indep-PhaseAware-Shuffled',
         'Indep-PhaseAware-Oracle','Joint-Stereo-PVQ','DispComp-Pred-PVQ']
RATES = (256,512,1024)
QUALITY = ['mse_l','lpips_l','mse_r','lpips_r','latent_l','latent_r','native_r']
REGIONS = ['nocc','texture','boundary']
DEC = ['zncc','raft','direct','field']


def sum2(x):
    return x.sum((-1,-2),dtype=np.float64)


def calibrate(p,gt,m,groups):
    # OLS on every other physical unit, estimated from sufficient statistics.
    stats = np.stack([sum2(m),sum2(p*m),sum2(gt*m),sum2(p*p*m),sum2(p*gt*m)],1)
    _,idx = np.unique(groups,return_inverse=True)
    folds = np.zeros((idx.max()+1,5))
    np.add.at(folds,idx,stats)
    n,x,y,xx,xy = (stats.sum(0)-folds[idx]).T
    slope = (xy-x*y/n)/np.maximum(xx-x*x/n,1e-10)
    intercept = (y-slope*x)/n
    return slope,intercept,stats


def collect(task):
    real = task=='C'
    truth = np.load(guard.CACHE/'truth.npz')
    pixels = np.load(guard.CACHE/(task+'pixels.npz'))
    if real:
        groups,gt,masks = truth['names'],truth['gt'].astype(float),truth['masks']
        scale = truth['scale']
        meta = {a:truth[a] for a in ('y','x','off')}
    else:
        groups = pixels['idx']
        gt = pixels['d'][:,None,None].astype(float)
        masks = np.ones((len(groups),1,120,57),bool)
        scale = np.ones(len(groups))
        meta = dict(d=pixels['d'])
    rows = []
    for rate in RATES:
        for c,name in enumerate(NAMES):
            key = f'{task}{rate}_{c}'
            with np.load(guard.CACHE/(key+'.npz')) as arr:
                k,off,field,bits = arr['k'],arr['off'],arr['field'],arr['wire'].shape[1]*8
            assert rate==bits and np.all(off%8==0)
            with np.load(guard.CACHE/(key+'out.npz')) as out:
                q,maps = out['q'],out['maps']
            for j,dec in enumerate(DEC if c==5 else DEC[:3]):
                if dec=='field':
                    if field.shape[1]==4:
                        grid = field.reshape(-1,2,2)[:,(np.arange(4,124)>=64).astype(int)]
                        pred = grid[:,:,(np.arange(51,108)>=64).astype(int)]
                    else:
                        pred = np.broadcast_to(field[:,:,None],masks[:,0].shape)
                    p = (pred+off[:,None,None]).astype(float)
                else:
                    p = maps[:,j].astype(float)
                slope,bias,mom = calibrate(p,gt,masks[:,0],groups)
                row = dict(scene_id=groups,crop=np.arange(len(groups)),rate=rate,codec=name,decoder=dec,
                           k=k,slope=slope,bias=bias,**meta,**dict(zip(QUALITY,q.T)),
                           **dict(zip(['n','sx','sy','sxx','sxy'],mom.T)))
                for suffix,v in [('raw',p),('cal',slope[:,None,None]*p+bias[:,None,None])]:
                    err = v-gt
                    for reg,m in zip(REGIONS,masks.transpose(1,0,2,3)):
                        row[reg+'_n'] = sum2(m)
                        # Sums make empty boundary subsets unambiguous.
                        row[reg+'_'+suffix+'_sse'] = sum2(err**2*m)
                        row[reg+'_'+suffix+'_bad'] = sum2((abs(err)>2)&m)
                        if real:
                            row[reg+'_'+suffix+'_inv'] = row[reg+'_'+suffix+'_sse']*scale**2
                rows.append(pd.DataFrame(row))
    df = pd.concat(rows,ignore_index=True)
    assert np.isfinite(df.select_dtypes('number')).all().all()
    df.to_csv(guard.OUT/f'stage_{task.lower()}_per_crop.csv',index=False)


def scenes(df,real):
    keys = ['rate','codec','decoder','scene_id']
    agg = df.groupby(keys)
    table = agg[QUALITY].mean()
    sums = agg.sum(numeric_only=True)
    for reg in REGIONS if real else REGIONS[:1]:
        n = sums[reg+'_n']
        assert (n>0).all()
        table[reg+'_n'] = n
        for suffix in ('raw','cal'):
            pre = reg+'_'+suffix+'_'
            for col,target in [('sse','mse'),('bad','bad2')]+([('inv','inverse_mse')] if real else []):
                table[pre+target] = sums[pre+col]/n
    return table.reset_index()


def compare(df,rate):
    t = df[df.rate==rate]
    cand,oracle = NAMES[1],NAMES[3]
    scores = {}
    for (name,dec),sub in t.groupby(['codec','decoder']):
        if name==oracle:
            continue
        for tag in ('raw','cal'):
            scores[(name,dec,tag)] = sub.sort_values('scene_id')['nocc_'+tag+'_mse'].to_numpy()
    def best(test):
        return min((k for k in scores if test(*k)),key=lambda k:scores[k].mean())
    ca = best(lambda name,*_:name==cand)
    ba = best(lambda name,*_:name!=cand)
    ordinary = best(lambda name,dec,_:name!=cand and dec!='field')
    direct = best(lambda name,dec,_:name!=cand and dec=='direct')
    a,b = scores[ca],scores[ba]
    if b.mean()==0:
        return dict(candidate=ca,baseline=ba,mean_candidate=a.mean(),mean_baseline=0,
                    gain=None,reason="zero baseline MSE",best_image_or_latent=ordinary,
                    gain_vs_image_or_latent=1-a.mean()/scores[ordinary].mean(),
                    best_direct=direct,gain_vs_direct=1-a.mean()/scores[direct].mean())
    rng = np.random.default_rng(61)
    ids = rng.integers(0,len(a),(10000,len(a)))
    sample = 1-a[ids].mean(1)/b[ids].mean(1)
    return dict(candidate=ca,baseline=ba,mean_candidate=a.mean(),mean_baseline=b.mean(),
                gain=1-a.mean()/b.mean(),ci=np.percentile(sample,[2.5,97.5]).tolist(),
                positive=int((a<b).sum()),scene_gains=(1-a/b).tolist(),scenes=sorted(t.scene_id.unique().tolist()),
                best_image_or_latent=ordinary,gain_vs_image_or_latent=1-a.mean()/scores[ordinary].mean(),
                best_direct=direct,gain_vs_direct=1-a.mean()/scores[direct].mean())


def summarize():
    out = {}
    for task in ('B','C'):
        data = pd.read_csv(guard.OUT/f'stage_{task.lower()}_per_crop.csv')
        table = scenes(data,task=='C')
        if task=='C':
            table.to_csv(guard.OUT/'stage_c_per_scene.csv',index=False)
        avg = table.groupby(['rate','codec','decoder']).mean(numeric_only=True)
        metrics = [s for s in avg.columns if s.endswith(('mse','bad2'))]
        quality = table.groupby(['rate','codec'])[QUALITY].mean()
        comparison = []
        for rate in RATES:
            for name in NAMES:
                v = quality.loc[rate,NAMES[1]]
                u = quality.loc[rate,name]
                diff = {k:float(v[k]-u[k] if 'lpips' in k else v[k]/u[k]-1) for k in QUALITY}
                ok = all(abs(diff[k])<=(.01 if 'lpips' in k else .05) for k in QUALITY[:-1])
                comparison.append(dict(rate=rate,baseline=name,matched=ok,**diff))
        out[task] = dict(metrics=avg[metrics].reset_index().to_dict('records'),
                         quality=quality.reset_index().to_dict('records'),checks=comparison,
                         gains={str(rate):compare(table,rate) for rate in RATES})
    guard.dump('stage_bc_summary.json',out)
    return out


if __name__=='__main__':
    for task in ('B','C'):
        collect(task)
    summarize()
