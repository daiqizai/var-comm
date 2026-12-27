"""Independent CPU audit. Imports neither inference nor reporting code."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
DIRECT = 'Direct_Y'
WIENER = 'Wiener_Sharpen_0NFE'
G0,G2 = 'CFG_gamma0','CFG_gamma2'
GENERATORS = ['CFG_gamma'+str(g) for g in (0,.5,1,1.5,2)]+[
    'VarMatched_gamma1','VarMatched_gamma0','Stepwise_Proj']
D,O,B = 'Deploy_Direct_256','Deploy_OrigGen_gamma2_256','Deploy_ZeroRetrainBest_256'
LOCAL = 'Deploy_LocalCSI_4of16_Gate'
DIG,FULL = 'Killer_Digital_32bit_SideChannel_256','Digital_64bit_All16_256'
errors = []


def equal(left,right):
    if isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left:
            equal(left[key],right[key])
    elif isinstance(left,str) or left is None:
        assert left==right
    else:
        a,b = np.asarray(left,dtype=float),np.asarray(right,dtype=float)
        assert a.shape==b.shape
        err = float(np.max(np.abs(a-b)))
        assert err<1.e-12,(err,a.flat[0],b.flat[0])
        errors.append(err)


def read(p):
    if 'holdout_locked' in str(p) or 'holdout_locked' in str(p.resolve()):
        raise ValueError('Locked path denied')
    return p.read_bytes()


def sha(p):
    return hashlib.sha256(read(p)).hexdigest()


def data(p):
    import io
    with np.load(io.BytesIO(read(p))) as z:
        return dict(z)


def dist(x):
    return {'estimate':x[0],'ci95':np.percentile(x[1:],[2.5,97.5]),
            'lcb95':np.percentile(x[1:],5)}


def summarize(n):
    draws = np.random.default_rng(41804).multinomial(n,[1/n]*n,2000)
    mult = np.concatenate([np.ones((1,n)),draws])
    def sums(x):
        # Accumulate sequentially within a cluster before resampling clusters.
        counts = np.add.accumulate(np.asarray(x,dtype=float).reshape(n,-1),axis=1)[:,-1]
        return mult @ counts
    return sums


def budget(k):
    if k in (DIRECT,WIENER):
        return 0,0
    return 12,24 if k in ('CFG_gamma0.5','CFG_gamma1.5',G2,'R001_fixed_sigma_gamma2') else 12


def health(src,pre,cal):
    ij = src['pairs']
    idx = ij.flatten()
    other = ij[:,::-1].flatten()
    label = src['digit']
    assert len(set(idx))==len(idx)==len(set(src['ids']))
    equal(len(idx),64 if pre else (900 if cal else 1800))
    if not pre:
        combos,counts = np.unique(label[ij],axis=0,return_counts=True)
        equal(combos,list(itertools.combinations(range(10),2)))
        assert np.all(counts==(10 if cal else 20))
    record = dict(images=len(idx))
    for k,mat in [('A_x',src['clean']),('A_DE',src['codec'])]:
        record[k] = (mat.argmax(1)==label).mean()
        record[k+'_binary'] = np.mean(mat[idx,label[idx]]>mat[idx,label[other]])
    return record


def fading(raw,c):
    h = raw['H']
    if not c:
        assert (h==1.).all()
    else:
        assert (h>=0).all() and (h[:,::2]==h[:,1::2]).all()
        equal(h[:,::2]==0,(np.arange(8)-raw['burst'][:,None])%8<2)


def design(src,d,c):
    n = len(src['pairs'])
    grid = list(itertools.product([0,1],[0,1.2,2.4,3.6],[-1,0,1,2],[.65,1.05,1.55]))
    swap,s,l,sig = np.tile(grid,(n,1)).T
    i,j = src['pairs'].repeat(96,axis=0).T
    a,b = np.where(swap,j,i),np.where(swap,i,j)
    equal(d['pair'],np.repeat(np.arange(n),96))
    equal(d['minus'],src['digit'][a])
    equal(d['plus'],src['digit'][b])
    equal(d['truth'],np.where(d['X']==1,b,a))
    equal(d['S'],s)
    equal(d['L'],l)
    equal(d['sigma'],sig)
    fading(d,c)
    za,zb = src['z'][a]*d['H'],src['z'][b]*d['H']
    equal(d['norm'],np.linalg.norm(za-zb,axis=1)/sig)
    llr = (((d['Y']-za)**2-(d['Y']-zb)**2).sum(axis=1))/(2*sig**2)
    equal(llr,d['Lambda'])
    equal(llr,s+l)
    assert (d['norm']>1e-4).all()


def calibration(src,d,par):
    equal(par['cov'],np.cov(src['z'],rowvar=False))
    h = (d['S']==3.6)&(d['L']==2)&(d['X']>0)
    def utility(k):
        return (d[k][h,0]>=0).mean()-d[k][:,1].mean()
    for prefix,selected,metric in [('w',WIENER,'wiener_cal'),('p','Stepwise_Proj','projection_cal')]:
        keys = [k for k in d if k.startswith(prefix) and k[1].isdigit()]
        grid = {k:utility(k) for k in keys}
        equal(grid,par[metric])
        win = max(keys,key=utility)
        equal(d[selected],d[win])
        if prefix=='w':
            equal(win,'w'+str(int(par['sphere']))+'_'+str(par['kappa']))
        else:
            equal(win,'p'+str(par['tau']))
    f0,f2 = [d[k][:,1].mean() for k in (DIRECT,G2)]
    score = {}
    for k in GENERATORS:
        if k!=G2:
            ratio = (f0-d[k][:,1].mean())/(f0-f2) if f0>f2 else 0
            score[k] = utility(k)+.25*min(1,max(0,ratio))
    equal(score,par['rescue_cal'])
    equal(par['best'],max(score,key=score.get))


def matched(src,d,summary,par,c):
    n = len(src['pairs'])
    sums = summarize(n)
    s,l = d['S'],d['L']
    rare = d['X']>0
    hi = rare & (s==3.6)&(l==2)
    nc = (s==0)&(l==2)
    equal(summary['pairs'],n)
    equal(summary['rows'],n*96)
    equal(summary['rare_high_n'],hi.sum())
    equal(summary['identifiable_fraction'],1.)
    equal(summary['max_Lambda_error'],abs(d['Lambda']-s-l).max())
    def high(x):
        return sums(hi*x)/sums(hi)
    def beta(g,x,mask):
        centered = (x-x.mean())*mask
        return sums(centered*g)/np.square(centered).sum()
    acc,feat,neutral = {},{},{}
    arms = [DIRECT,WIENER,*GENERATORS]
    assert set(summary['methods'])==set(arms+([] if c else ['R001_fixed_sigma_gamma2']))
    for k,info in summary['methods'].items():
        arr = d[k]
        g,f = arr[:,:2].T
        row = np.arange(len(s))
        # CUDA Reader subtracts the two float32 logits on device.
        equal(g,(arr[row,d['plus']+2].astype('f')-arr[row,d['minus']+2].astype('f')))
        correct = (g>=0)==rare
        acc[k],feat[k],neutral[k] = high(correct),sums(f)/len(s),sums(nc&correct)/nc.sum()
        steps,branches = budget(k)
        result = dict(steps=steps,branch_nfe=branches,rare_high=dist(acc[k]),
                      feature_distance=dist(feat[k]),feature_rare_high=dist(high(f)),
                      accuracy=dist(sums(correct)/len(s)),non_conflict=dist(neutral[k]),
                      beta_L=dist(beta(g,l,1)),beta_S=dist(beta(g,s,1)),
                      beta_S_by_sigma={str(x):dist(beta(g,s,d['sigma']==x)) for x in (.65,1.05,1.55)})
        if k.startswith('CFG_gamma'):
            pred = 1-float(k[9:])
            result.update(prediction=pred,slope_residual=dist(beta(g,s,1)-pred))
        equal(info,result)
    base = []
    for field in ('clean','codec'):
        m = src[field]
        base.append(high(m[d['truth'],d['plus']]>=m[d['truth'],d['minus']]))
    vals = np.stack([*base,acc[DIRECT],acc[G0],acc[G2]])
    deltas = -np.diff(vals,axis=0)
    equal(deltas.sum(0),vals[0]-vals[-1])
    names = ['A_x','A_DE','A_Y','A_gamma0','A_gamma2','Delta_render','Delta_channel',
             'Delta_uncond','Delta_cond','total']
    equal(summary['layers'],dict(zip(names,map(dist,[*vals,*deltas,deltas.sum(0)]))))
    assert len(summary['time_sharing'])==11
    for i,item in enumerate(summary['time_sharing']):
        q = i/10
        choose = d['coin']<q
        v = d[DIRECT][:,:2].copy()
        v[choose] = d[G2][choose,:2]
        def point(a,f,r):
            return dict(steps=12*a,branch_nfe=24*a,feature=f,rare=r)
        def mix(x):
            return x[DIRECT][0]+q*(x[G2][0]-x[DIRECT][0])
        equal(item,dict(q=q,actual=point(choose.mean(),v[:,1].mean(),(v[hi,0]>=0).mean()),
                        expected=point(q,mix(feat),mix(acc))))
    for k in arms:
        gain = feat[DIRECT]-feat[G2]
        q = (feat[DIRECT]-feat[k])/gain
        inside = (gain>0)&(feat[k]<=feat[DIRECT])&(feat[k]>=feat[G2])
        delta = acc[k]-acc[DIRECT]-q*(acc[G2]-acc[DIRECT])
        bound = np.percentile(np.where(inside,delta,-1.)[1:],5)
        loss = neutral[G2]-neutral[k]
        steps,calls = budget(k)
        checks = dict(rare=dist(acc[k])['lcb95']>=.55, perceptual=gain[0]>0 and dist(q)['lcb95']>=.5,
                      hull=inside[0] and bound>=.03,zero_extra_symbols=True,
                      compute=steps<=12 and calls<=24,non_conflict=loss[0]<=.01)
        equal(summary['gates'][k],dict(rho_P=dist(q),in_segment=inside[0],
              support_fraction=inside[1:].mean(),matched_hull_q=q[0] if inside[0] else None,
              delta_acc_vs_hull=delta[0] if inside[0] else None,
              delta_lcb95=bound if inside[0] else None,non_conflict_loss=dist(loss),
              non_conflict_loss_vs_direct=dist(neutral[DIRECT]-neutral[k]),extra_symbols=0,
              tests=checks,passed=all(checks.values())))
    equal(summary['calibrated_rescue'],par['best'])
    equal(summary['calibrated_pass'],summary['gates'][par['best']]['passed'])


def frames(src,d,c,par,summary=None):
    ids = d['truth']
    n = len(ids)//16
    equal(len(np.unique(ids)),len(ids))
    equal(n,len(src['digit'])//16)
    y = src['digit'][ids]
    rare = d['X']==1
    equal(y,np.where(rare,d['plus'],d['minus']))
    assert (d['plus']!=d['minus']).all()
    fading(d,c)
    h = d['H']
    equal(d['Y'],d['tx']*h+d['noise'])
    equal(d['digital_y'],d['digital_tx']*h+d['noise'])
    equal(d['tx'],src['z'][ids]/np.linalg.norm(src['z'][ids],axis=1,keepdims=True)*4)
    # Recover the codebook via four systematic bits and independent parity equations.
    words = np.zeros((16,8),int)
    words[:,[2,4,5,6]] = [[int(bit) for bit in f'{k:04b}'[::-1]] for k in range(16)]
    for j in (1,2,4):
        words[:,j-1] = words[:,np.arange(1,9)&j!=0].sum(1)%2
    words[:,7] = words.sum(1)%2
    assert np.min(np.count_nonzero(words[1:],axis=1))==4
    book = 1-2*words[:10]
    equal(d['sender'],src['clean'][ids].argmax(1))
    equal(d['digital_tx'][:,:8],book[d['sender']])
    pca = par['pca']
    proj = (src['z'][ids]-pca['center'])@np.array(pca['axes'])
    equal(d['digital_tx'][:,8:],proj*np.sqrt(8)/np.linalg.norm(proj,axis=1)[:,None])
    if summary is None:
        cov = np.cov(src['z'].T)
        equal(pca['center'],src['z'].mean(0))
        axes = np.asarray(pca['axes'])
        equal(axes.T@cov@axes,np.diag(np.linalg.eigvalsh(cov)[::-1][:8]))
        u = (src['z']-pca['center'])@axes
        u *= np.sqrt(8)/np.linalg.norm(u,axis=1)[:,None]
        equal(pca['mean'],u.mean(0))
        equal(pca['cov'],np.cov(u.T))
        equal(pca['cross'],np.cov(src['z'].T,u.T)[:16,16:])
    sig2 = d['sigma']**2
    gain = h[:,8:]
    mat = gain[:,None,:]*gain[:,:,None]*np.array(pca['cov'])+np.eye(8)*sig2[:,None,None]
    rhs = d['digital_y'][:,8:]-gain*pca['mean']
    zhat = (np.linalg.solve(mat,rhs[...,None])[...,0]*gain)@np.array(pca['cross']).T+pca['center']
    equal(d['digital_latent'],zhat)
    pred = ((d['digital_y'][:,:8]*h[:,:8])@book.T)/sig2[:,None]
    equal(pred,d[FULL][:,2:])
    equal(pred.argmax(1),d['decoded'])
    equal(d[FULL][:,1],d['digital_render'][:,1])
    equal(d[DIG][::2],d[FULL][::2])
    equal(d[DIG][1::2],d[D][1::2])
    def top(values):
        mask = np.zeros((n,16),bool)
        for i,frame in enumerate(values.reshape(n,16)):
            mask[i,sorted(range(16),key=lambda j:-frame[j])[:4]] = True
        return mask.flatten()
    obs = 1/(1+np.abs(d[D][:,0]))+np.where(d[D][:,0]>=0,d['S']/3.6,0.)
    quality = (1/(1+(h/d['sigma'][:,None])**2)).mean(1)
    perm = np.concatenate([v[p] for v,p in zip(quality.reshape(n,16),d['shuffle'])])
    w = par['weight']
    routes = {LOCAL:obs+w*quality,'NoCSI_Conflict_4of16_Gate':obs,
              'CSI_Only_4of16_Gate':np.sign(w)*quality,'Shuffled_CSI_4of16_Gate':obs+w*perm,
              'Fixed_Random_4of16_Hull':d['coin']}
    for k,score in routes.items():
        use = top(score)
        equal(use,d[k+'_mask'])
        equal(d[k][~use],d[D][~use])
    if summary is None:
        def utility(x):
            return (x[:,2:].argmax(1)==y).mean()-x[:,1].mean()
        digital = {k:utility(d[k]) for k in (DIG,FULL)}
        equal(digital,par['digital_cal'])
        equal(par['digital_choice'],max(digital,key=digital.get))
        choices = {str(float(r)):utility(np.where(top(obs+r*quality)[:,None],d[B],d[D]))
                   for r in (-4,-2,-1,1,2,4)}
        equal(choices,par['routing_cal'])
        equal(w,float(max(choices,key=choices.get)))
        return
    total = summarize(n)
    methods,acc,feat = {},{},{}
    for k in [D,O,B,*routes,DIG,FULL]:
        out = d[k]
        tx = d['tx'].copy()
        bits = 0
        if k==DIG:
            tx[::2] = d['digital_tx'][::2]
            bits = 32
        elif k==FULL:
            tx = d['digital_tx']
            bits = 64
        equal((tx**2).sum(1),np.full(len(tx),16.))
        frame = tx.reshape(n,-1)
        energy_error = abs(np.square(frame).sum(1)-256).max()
        assert energy_error<1.e-12
        generated = {O:16,B:16}.get(k,4 if k in routes else 0)
        calls = budget(G2 if k==O else par['best'])[1]
        correct = out[:,2:].argmax(1)==y
        acc[k],feat[k] = total(correct)/len(y),total(out[:,1])/len(y)
        methods[k] = dict(top1=dist(acc[k]),binary=dist(total((out[:,0]>=0)==rare)/len(y)),
                         rare_top1=dist(total(correct&rare)/total(rare)),feature_distance=dist(feat[k]),
                         uses=frame.shape[1],energy=256,max_energy_error=energy_error,info_bits=bits,
                         index_bits=0,generated=generated,steps_per_block=generated*.75,
                         branch_nfe_per_block=calls*generated/16)
    contrasts = {k:dict(top1=dist(acc[LOCAL]-acc[k]),feature=dist(feat[LOCAL]-feat[k]))
                 for k in methods if k!=LOCAL}
    equal(summary,dict(frames=n,blocks=len(y),methods=methods,selected_digital=par['digital_choice'],
                       generated_arm=par['best'],routing_weight=w,local_minus=contrasts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true')
    a = parser.parse_args()
    mode = 'preflight' if a.preflight else 'dev'
    out = a.out/mode
    raw = read(out/(mode+'_summary.json'))
    if mode=='dev':
        assert raw==read(HERE/'dev_summary.json')
    report = json.loads(raw)
    assert report['mode']==mode and report['bootstrap_replicates']==2000
    lock = json.loads(read(out/'calibration_lock.json'))
    equal(report['lock_sha256'],sha(out/'calibration_lock.json'))
    assert lock['manifest']=='8e8efa7e2e61f2b834732e4df8a20bb53a69e204d0d5c371a127e9df6663dd9b'
    assert lock['checkpoint']=='fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a'
    for name in ['run_exp1.py','protocol.py','deployment.py','report.py']:
        equal(sha(HERE/name),lock['code'][name])
    for name in ('manifest','checkpoint','receiver','code'):
        equal(lock[name],report['audit'][name])
    assert set(report['matched'])==set(lock['params'])=={'D0_C0','D0_C1','D1_C0','D1_C1'}
    assert set(report['deployment'])=={'D0_C0','D0_C1'}
    seen = {}
    for split in ('cal','eval'):
        cal = split=='cal'
        table = {}
        for domain in ['D0','D1']+(['D1_inverted'] if cal else []):
            src = data(out/f'{split}_{domain}.npz')
            table[domain] = health(src,a.preflight,cal)
            if domain.endswith('inverted'):
                continue
            if cal:
                seen[domain] = set(src['ids'])
            else:
                assert seen[domain].isdisjoint(src['ids'])
            for c in range(2):
                key = f'{domain}_C{c}'
                par = lock['params'][key]
                equal(report['calibration'][key],{k:v for k,v in par.items() if k not in ('pca','cov')})
                d = data(out/f'{split}_{key}.npz')
                design(src,d,c)
                if cal:
                    calibration(src,d,par)
                else:
                    matched(src,d,report['matched'][key],par,c)
                if domain=='D0':
                    frames(src,data(out/f'{split}_{key}_frames.npz'),c,par,
                           None if cal else report['deployment'][key])
        m = table['D1']
        passed = bool(m['A_x']>=.95 and m['A_DE']>=.85 and table['D0']['A_DE']-m['A_DE']<=.1)
        equal(report['health'][split],dict(table,passed=passed))
    assert report['mnist_ood_health_passed'] is passed
    equal(report['mnist_status'],'HEALTHY' if passed else 'OOD_ENCODER_COLLAPSE')
    print(json.dumps(dict(mode=mode,checks=len(errors),max_abs_diff=max(errors),
                          summary_sha256=hashlib.sha256(raw).hexdigest(),verified=True)))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main()
