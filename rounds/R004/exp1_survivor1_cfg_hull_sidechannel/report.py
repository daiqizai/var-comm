"""Paired nonparametric inference from lossless raw records."""
import numpy as np
import deployment as dep
from protocol import (json, digest, cost, SEED, DIRECT, WIENER, G2, G0, ARMS, LEGACY,
                      CFG, SIG)

REPS = 2000


def load(path):
    with np.load(path) as f:
        return dict(f)


def health(src):
    idx = src['pairs'].ravel()
    other = src['pairs'][:,::-1].ravel()
    label = src['digit']
    record = {'images':len(idx)}
    for field,k in [('clean','A_x'),('codec','A_DE')]:
        values = src[field]
        record[k] = (values[idx].argmax(1)==label[idx]).mean()
        record[k+'_binary'] = (values[idx,label[idx]]>values[idx,label[other]]).mean()
    return record


def weights(n):
    rng = np.random.default_rng(SEED+100)
    return np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=REPS)])


def interval(x):
    q = np.quantile(x[1:],[.025,.05,.975])
    return dict(estimate=x[0],ci95=q[[0,2]],lcb95=q[1])


def analyze(src,d,c,best):
    pair = d['pair']
    n = len(src['pairs'])
    w = weights(n)
    s,l = d['S'],d['L']
    rare = d['X']==1
    hi = (s==3.6)&(l==2)&rare
    nc = (s==0)&(l==2)
    def total(x):
        return w @ np.bincount(pair,weights=x,minlength=n)
    den = total(hi)
    def high(x):
        return total(x*hi)/den
    methods,acc,feat,neutral = {},{},{},{}
    for arm in ARMS+([] if c else [LEGACY]):
        g,f = d[arm][:,:2].T
        correct = (g>=0)==rare
        acc[arm] = high(correct)
        feat[arm] = total(f)/len(f)
        neutral[arm] = total(correct*nc)/nc.sum()
        slope = total(g*(s-1.8))/((s-1.8)**2).sum()
        steps,calls = cost(arm)
        record = dict(beta_S=interval(slope),beta_L=interval(total(g*(l-.5))/((l-.5)**2).sum()),
                      rare_high=interval(acc[arm]),feature_distance=interval(feat[arm]),
                      feature_rare_high=interval(high(f)),accuracy=interval(total(correct)/len(g)),
                      non_conflict=interval(neutral[arm]),steps=steps,branch_nfe=calls,
                      beta_S_by_sigma={str(sig):interval(total(g*(s-1.8)*(d['sigma']==sig))*3/
                                                        ((s-1.8)**2).sum()) for sig in SIG})
        if arm in CFG:
            record.update(prediction=1-CFG[arm],slope_residual=interval(slope-(1-CFG[arm])))
        methods[arm] = record
    def read(field):
        logits = src[field][d['truth']]
        row = np.arange(len(pair))
        return high(logits[row,d['plus']]>=logits[row,d['minus']])
    sequence = [read('clean'), read('codec'), acc[DIRECT], acc[G0], acc[G2]]
    layers = {k:interval(v) for k,v in zip(['A_x','A_DE','A_Y','A_gamma0','A_gamma2'],sequence)}
    for i,k in enumerate(['render','channel','uncond','cond']):
        layers['Delta_'+k] = interval(sequence[i]-sequence[i+1])
    layers['total'] = interval(sequence[0]-sequence[-1])
    mixtures = []
    for i in range(11):
        q = i/10
        mask = d['coin']<q
        gap,f = np.where(mask[:,None],d[G2][:,:2],d[DIRECT][:,:2]).T
        mixtures.append(dict(q=q,actual=dict(feature=f.mean(),rare=(gap[hi]>=0).mean(),
                                             steps=12*mask.mean(),branch_nfe=24*mask.mean()),
                             expected=dict(feature=(1-q)*feat[DIRECT][0]+q*feat[G2][0],
                                           rare=(1-q)*acc[DIRECT][0]+q*acc[G2][0],
                                           steps=12*q,branch_nfe=24*q)))
    gates = {}
    denom = feat[DIRECT]-feat[G2]
    for arm in ARMS:
        rho = np.divide(feat[DIRECT]-feat[arm],denom,out=np.zeros_like(denom),where=denom!=0)
        valid = (rho>=0)&(rho<=1)&(denom>0)
        excess = acc[arm]-((1-rho)*acc[DIRECT]+rho*acc[G2])
        loss = neutral[G2]-neutral[arm]
        steps,calls = cost(arm)
        # Outside the segment no matched comparison exists. Count invalid replicates
        # as worst-case accuracy differences for a conservative lower bound.
        lower = np.quantile(np.where(valid[1:],excess[1:],-1.),.05)
        tests = dict(rare=methods[arm]['rare_high']['lcb95']>=.55,
                     perceptual=denom[0]>0 and interval(rho)['lcb95']>=.50,
                     hull=valid[0] and lower>=.03, zero_extra_symbols=True,
                     compute=steps<=12 and calls<=24, non_conflict=loss[0]<=.01)
        gates[arm] = dict(rho_P=interval(rho),in_segment=valid[0],
                          support_fraction=valid[1:].mean(),
                          matched_hull_q=rho[0] if valid[0] else None,
                          delta_acc_vs_hull=excess[0] if valid[0] else None,
                          delta_lcb95=lower if valid[0] else None,
                          non_conflict_loss=interval(loss),
                          non_conflict_loss_vs_direct=interval(neutral[DIRECT]-neutral[arm]),
                          extra_symbols=0,tests=tests,passed=all(tests.values()))
    return dict(pairs=n,rows=len(pair),identifiable_fraction=(d['norm']>1e-4).mean(),
                max_Lambda_error=abs(d['Lambda']-s-l).max(),rare_high_n=hi.sum(),
                methods=methods,layers=layers,time_sharing=mixtures,gates=gates,
                calibrated_rescue=best,calibrated_pass=gates[best]['passed'])


def frame_report(src,d,par):
    n = len(d['X'])//16
    w = weights(n)
    y = src['digit'][d['truth']]
    rare = d['X']==1
    def total(x):
        return w @ x.reshape(n,16).sum(1)
    results,acc,features = {},{},{}
    for arm in [dep.D,dep.O,dep.B,*dep.ROUTES,dep.DIG,dep.FULL]:
        out = d[arm]
        ok = out[:,2:].argmax(1)==y
        acc[arm] = total(ok)/len(y)
        features[arm] = total(out[:,1])/len(y)
        gen = 4 if arm in dep.ROUTES else 16 if arm in (dep.O,dep.B) else 0
        steps,calls = cost(G2 if arm==dep.O else par['best'])
        bits = 32 if arm==dep.DIG else 64 if arm==dep.FULL else 0
        tx = d['tx'].copy()
        if bits:
            tx[::64//bits] = d['digital_tx'][::64//bits]
        results[arm] = dict(top1=interval(acc[arm]),binary=interval(total((out[:,0]>=0)==rare)/len(y)),
                            rare_top1=interval(total(ok&rare)/total(rare)),
                            feature_distance=interval(features[arm]),uses=256,
                            max_energy_error=abs((tx.reshape(n,256)**2).sum(1)-256).max(),
                            energy=256,info_bits=bits,index_bits=0,generated=gen,
                            steps_per_block=steps*gen/16,branch_nfe_per_block=calls*gen/16)
    return dict(frames=n,blocks=n*16,methods=results,selected_digital=par['digital_choice'],
                generated_arm=par['best'],routing_weight=par['weight'],
                local_minus={arm:dict(top1=interval(acc[dep.LOCAL]-acc[arm]),
                                      feature=interval(features[dep.LOCAL]-features[arm]))
                             for arm in results if arm!=dep.LOCAL})


def build(out,mode,lockfile):
    lock = json.loads(lockfile.read_text())
    split = 'confirm' if mode=='confirm' else 'eval'
    result = dict(experiment='R004-EXP1',mode=mode,lock_sha256=digest(lockfile),
                  audit={k:lock[k] for k in ['manifest','checkpoint','receiver','code']},
                  bootstrap_replicates=REPS,health={},matched={},deployment={},calibration={})
    result['audit'].update(steps=12,networks=['Reader','Encoder','Decoder','Score'],
                           frozen=True,epsilon='eps_u + gamma*(eps_c-eps_u) - eta*grad',
                           grad='H^T(Y-Hv)/sigma^2',legacy_sigma=1.05,
                           variance_matched='sigma^2 + eta^2 H^2',gamma0_context='zero',
                           gamma1='conditional',gamma2_prediction=-1)
    for part in ([split] if split=='confirm' else ['cal',split]):
        table = result['health'][part] = {}
        for domain in ['D0','D1']+(['D1_inverted'] if part=='cal' else []):
            table[domain] = health(load(out/f'{part}_{domain}.npz'))
        m,v = table['D1'],table['D0']
        table['passed'] = m['A_x']>=.95 and m['A_DE']>=.85 and v['A_DE']-m['A_DE']<=.1
    passed = result['health'][split]['passed']
    result.update(mnist_ood_health_passed=passed,
                  mnist_status='HEALTHY' if passed else 'OOD_ENCODER_COLLAPSE')
    for key,par in lock['params'].items():
        result['calibration'][key] = {k:v for k,v in par.items() if k not in ('cov','pca')}
        src = load(out/f'{split}_{key[:2]}.npz')
        result['matched'][key] = analyze(src,load(out/f'{split}_{key}.npz'),int(key[-1]),par['best'])
        if key.startswith('D0'):
            result['deployment'][key] = frame_report(src,load(out/f'{split}_{key}_frames.npz'),par)
    return result
