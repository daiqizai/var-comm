"""Equal-patient summaries, paired contrasts and gate evaluation."""
import numpy as np

from grids import NESTED, SYMMETRIC, UNILATERAL
from receivers import METRICS, RX

SEED = 20261228
B = 20000
CONTROL = 'Misaligned_500ms_Control/'
QUANTILES = {'LCB_98.75':.0125, 'UCB_98.75':.9875, 'LCB_95':.05, 'UCB_95':.95}


def resampler():
    draw = np.random.default_rng(SEED).integers(100,size=(B,100))
    weights = np.zeros((B,100))
    np.add.at(weights,(np.arange(B)[:,None],draw),1)
    return weights


def replicates(x,weights):
    valid = np.isfinite(x)
    clean = np.where(valid,x,0.)
    counts = valid.sum(axis=0)
    assert (counts>1).all()
    mean = clean.sum(axis=0)/counts
    loo = (clean.sum(axis=0)-clean)/(counts-valid)
    boot = (weights@clean)/(weights@valid.astype(float))
    return mean,loo,boot


def report(mean,loo,boot,influence,mes=None):
    valid = np.isfinite(influence)
    good = boot[np.isfinite(boot)]
    ext = loo[np.isfinite(loo)]
    sd = np.std(influence[valid],ddof=1) if valid.sum()>1 else None
    return dict(mean=mean, G=int(valid.sum()), sd_paired=sd,
                MES=mes, G_req=7.85*(sd/mes)**2 if mes and sd is not None else None,
                LOO_ext=[ext.min(),ext.max()] if len(ext) else None,
                B_valid=len(good), **dict(zip(QUANTILES,np.quantile(good,list(QUANTILES.values()))))
                ) if len(good) else None


def ratio(a,b,weights,mes):
    # Ratio of patient means. Linearize only for the G_req variance.
    valid = np.isfinite(a)&np.isfinite(b)
    a,b = np.where(valid,a,np.nan),np.where(valid,b,np.nan)
    ma,la,sa = replicates(a,weights)
    mb,lb,sb = replicates(b,weights)
    if mb <= 0:
        return None
    est = ma/mb
    with np.errstate(divide='ignore',invalid='ignore'):
        result = report(est,la/lb,sa/sb,est+(a-est*b)/mb,mes)
    result['B_nonpositive_denominator'] = int((sb<=0).sum())
    return result


def gates(data,family,r,weights,t):
    a,b,c = [data[key][:,r] for key in
             (SYMMETRIC.format(family),UNILATERAL.format(family),NESTED)]
    col = 2+2*t
    loss, recovery = b[:,col]-a[:,col], b[:,col]-c[:,col]
    node = ratio(a[:,0]-b[:,0],a[:,0],weights,.10)
    diff = ratio(b[:,1]-a[:,1],a[:,1],weights,.05)
    ber = report(*replicates(loss,weights),loss,.02)
    recovered = ratio(recovery,loss,weights,.50)
    margin = recovery-.5*loss
    passed = dict(node_drop=node['mean']>=.10,
                  ber_increase=ber['mean']>=.020 and ber['LCB_98.75']>0,
                  diff_increase=diff['mean']>=.05 and diff['LCB_98.75']>0,
                  nested_recovery=recovered is not None and recovered['mean']>=.50)
    return dict(gates=passed,all_pass=all(passed.values()),node_drop=node,
                diff_increase=diff,ber_increase=ber,nested_recovery=recovered,
                recovery_minus_half_loss=report(*replicates(margin,weights),margin))


def summarize(data,family,weights):
    # Reuse one set of patient indices across every metric, model and family.
    keys = list(data)
    values = np.stack(list(data.values()),axis=1)
    baseline = values[:,keys.index(SYMMETRIC.format(family))][:,None]
    comparisons = values-np.broadcast_to(baseline,values.shape)
    for n,key in enumerate(keys):
        if key.startswith(CONTROL):
            comparisons[:,n] = values[:,n]-data[key[len(CONTROL):]]
    output = {}
    for label,arr in [('absolute',values),('paired_delta',comparisons)]:
        out = {}
        for n,key in enumerate(keys):
            x = arr[:,n].reshape(100,-1)
            means,loo,boot = replicates(x,weights)
            out[key] = {}
            for i,rx in enumerate(RX):
                row = {}
                for j,name in enumerate(METRICS):
                    k = i*len(METRICS)+j
                    mes = None
                    if label=='paired_delta':
                        if j in (2,4,6):
                            mes = .020
                        elif j in (0,1):
                            ref = values[:,n,i,j]-x[:,k]
                            mes = (.10 if j==0 else .05)*ref.mean()
                    row[name] = report(means[k],loo[:,k],boot[:,k],x[:,k],mes)
                out[key][rx] = row
        output[label] = out
    summary = {key:{rx:{metric:v['mean'] for metric,v in row.items()}
                    for rx,row in methods.items()} for key,methods in output['absolute'].items()}
    checks = {cut:{RX[r]:gates(data,family,r,weights,t) for r in [2,3]}
              for t,cut in enumerate(['q50','q25','q75'])}
    return dict(means=summary, gate_tests=checks),output
