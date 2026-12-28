"""Paired unit-level inference on exact conditional expectations."""
import numpy as np
from scipy.stats import t
from policy import P, METHODS

B = 10000


def diagnostic(bits):
    y,l,x,v = bits
    err = bits[1:]!=y
    def mean(a):
        return float(a.mean()) if a.size else None
    return dict(n=len(y), positives=int(y.sum()), accuracy=1-err.mean(1),
                error_correlation=np.corrcoef(err.astype(float)),
                disagreements=int((l!=x).sum()), verifier_error_disagree=mean(err[2,l!=x]),
                verifier_error_agree=mean(err[2,l==x]),
                false_positive=[mean(z[y==0]) for z in err],
                false_negative=[mean(z[y==1]) for z in err])


def tost(d):
    mu = d.mean()
    se = d.std(ddof=1)/np.sqrt(len(d))
    half = t.ppf(.95,len(d)-1)*se
    if se:
        lo = t.sf((mu+.005)/se,len(d)-1)
        hi = t.cdf((mu-.005)/se,len(d)-1)
    else:
        lo, hi = float(mu<=-.005),float(mu>=.005)
    ok = mu-half>-.005 and mu+half<.005
    return dict(gain=mu,se=se,ci90=[mu-half,mu+half],p_lower=lo,p_upper=hi,passed=bool(ok))


def paired(d, clusters=None):
    # Resampling counts of identical paired vectors is equivalent to resampling rows.
    if clusters is not None:
        d = np.stack([d[clusters==s].mean(0) for s in np.unique(clusters)])
    u, counts = np.unique(d,axis=0,return_counts=True)
    draws = np.random.default_rng(42).multinomial(len(d),counts/len(d),size=B)
    low, high = np.percentile(draws@u/len(d),[2.5,97.5],axis=0)
    return {key:[a,b,c] for key,a,b,c in zip(
        ['vs_48','vs_02','local_star','blind','matched','accuracy_star','local_mix'],
        d.mean(0),low,high)}


def summarize(values, clusters, star, peak):
    # method x state x utterance x [verification, error, loss]
    local, unv, blind, matched, _, _, aware, raw = values
    d = np.stack([aware[peak,:,0]-aware[s,:,0] for s in (0,-1)]+[
        local[star,:,2]-aware[star,:,2], (blind[:,:,2]-aware[:,:,2]).mean(0),
        (matched[:,:,2]-aware[:,:,2]).mean(0), raw[star,:,1]-unv[star,:,1],
        (local[:,:,2]-aware[:,:,2]).mean(0)],1)
    avg = values.mean(2)
    stats = dict(by_state=dict(zip(METHODS,avg)),mixture=dict(zip(METHODS,avg.mean(1))),
                 peak_p=P[peak],paired=paired(d),tost=tost(d[:,5]))
    if clusters is not None:
        stats['cluster'] = paired(d,clusters)
        stats['speakers'] = {s:dict(zip(METHODS,values[:,:,clusters==s].mean(2)))
                             for s in np.unique(clusters)}
    return stats


def gates(theory, primary):
    out = {'G1':theory['passed']}
    per_code = {}
    for n in ('3','5'):
        v = primary[n]['real']
        b = v['paired']
        def good(key, threshold):
            return bool(b[key][0]>=threshold and b[key][1]>0)
        hump = good('vs_48',.10) and good('vs_02',.10)
        per_code[n] = dict(G2=hump,G3=v['tost']['passed'] and good('local_star',.010),
                           G4=good('blind',.005) and good('matched',.005),
                           G5=hump and all(bool(b[k][0]>0) for k in
                                           ('local_star','blind','matched')))
    for g in ('G2','G3','G4','G5'):
        out[g] = all(row[g] for row in per_code.values())
    return dict(gates=out,by_code=per_code,all_pass=all(out.values()))
