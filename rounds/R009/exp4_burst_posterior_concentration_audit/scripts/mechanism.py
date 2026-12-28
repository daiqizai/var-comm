from collections import defaultdict
from data import spans,events
from masks import hours
import numpy as np

BINS = [0,.025,.05,.1,.2,.4,.6,.8,1.000001]


def audit(model,windows,rng):
    bins,overall,examples = [],{},{}
    for channel in ('iid','GE'):
        masks = hours(rng,len(windows),channel=='GE')
        assert masks.mean()==.2
        records = []
        for (st,s,x),reps in zip(windows,masks):
            ev = events(x)
            for rep,mask in enumerate(reps):
                y = x.copy()
                y[mask] = np.nan
                mode,mm,occ,first,seq = model.infer(y)
                for a,b in spans(mask):
                    phase = first[a:b]
                    pi = min(1.,float(phase.sum()))
                    assert pi>0 and phase.sum()<=1+1e-8
                    peak = float(phase.max())
                    q = min(1.,peak/pi)
                    m = int(b-a)
                    limit = 1/(1+q)
                    uniform = m/(m+1)
                    high = pi>.5
                    predicted = high and pi<limit
                    deleted = high and not seq[0,a:b].any()
                    marginal = high and 1-pi>peak
                    truth = [(t,d,p) for t,d,p in ev if t<b and t+d>a]
                    row = dict(length=m,pi=pi,q=q,corrected=limit,uniform=uniform,
                               bias=uniform-limit,high=int(high),predicted=int(predicted),
                               deleted=int(deleted),actual_and_predicted=int(deleted and predicted),
                               outside=int(deleted and not predicted),miss=int(predicted and not deleted),
                               marginal_mismatch=int(marginal!=predicted),
                               uniform_mismatch=int((high and pi<uniform)!=deleted),
                               uniform_extra=int(high and limit<=pi<uniform),
                               true_gap=int(bool(truth)),multiple=int(len(truth)>1),
                               single=0,ratio=0.,bound=0.,mmse_violation=0,
                               excess=0.,pulse_violation=0,contained=0,contained_violation=0,
                               true_events=len(truth),all_event_violations=0)
                    if truth:
                        val = float(mm[a:b,3].max())
                        for t,d,p in truth:
                            bound = pi*min(1,d*q)
                            row['all_event_violations'] += int(val/p > bound+1e-10)
                        if len(truth)==1:
                            pulse = np.convolve(phase,np.ones(d))[:m].max()
                            row.update(single=1,ratio=val/p,bound=bound,
                                       mmse_violation=int(val/p>bound+1e-10),
                                       excess=max(0.,val/p-bound),
                                       pulse_violation=int(pulse>bound+1e-10),
                                       contained=int(a<=t and t+d<=b),
                                       contained_violation=int(a<=t and t+d<=b and val/p>bound+1e-10))
                    for key,fail in [('Viterbi_outside',row['outside']),('Viterbi_miss',row['miss']),
                                     ('MMSE',row['mmse_violation'])]:
                        if fail and channel+'_'+key not in examples:
                            examples[channel+'_'+key] = dict(station=st,window=s,rep=rep,start=int(a),
                                viterbi_wet_hours=int((seq[0,a:b]>0).sum()),**row)
                    records.append(row)
        overall[channel] = aggregate(records)
        overall[channel]['erased_fraction'] = float(masks.mean())
        groups = defaultdict(list)
        for r in records:
            groups[int(np.searchsorted(BINS,r['q'],side='right')-1)].append(r)
        for i,g in sorted(groups.items()):
            bins.append(dict(channel=channel,q_left=BINS[i],q_right=min(1,BINS[i+1]),**aggregate(g)))
    return dict(channels=overall,counterexamples=examples),bins


def aggregate(rows):
    tot = {k:sum(r[k] for r in rows) for k in rows[0]}
    count = len(rows)
    out = dict(gaps=count)
    for k,v in tot.items():
        if k in ['length','pi','q','corrected','uniform','bias']:
            out['mean_'+k]=v/count
        elif k in ['ratio','bound']:
            out['mean_single_'+k]=v/tot['single'] if tot['single'] else None
        elif k=='excess': out['max_excess']=max(r[k] for r in rows)
        else: out[k]=v
    out['max_bias'] = max(r['bias'] for r in rows)
    out['high_agreement'] = 1-(tot['outside']+tot['miss'])/tot['high'] if tot['high'] else None
    return out
