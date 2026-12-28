"""Independent replay of terminal scores from endpoint and miss records."""
from data import *
from collections import defaultdict
def check_outputs():
    start=time.monotonic()
    record['rng']=cfg['seed']
    fresh=np.zeros((48,4,9))
    if Path('fresh_end.json').exists():
        for r in rows('fresh_dev_scores.csv'):
            fresh[int(r['episode']),int(r['action']),int(r['step'])]=float(r['cosine'])
        assert (fresh[:,:,8]>.999).all()
    table={}
    counts={}; alt=defaultdict(list)
    fresh_scores=defaultdict(list)
    coverage=0
    for task in tasks:
        for metric,f,l,info,means,x,tau in utility(task):
            y=x
            if task=='sd':
                if metric=='sla':
                    y=1/(1+np.exp(-40*(fresh-tau)))
                    y[:,:,0]=0
                elif metric=='exact': y=x[:,:,:9]
                else: y=fresh**float(metric[1:])
            table[metric,f]=(x,y)
    maxerr=0
    repairs=0
    for file in ['sd15_eval_episodes.csv','bbh_eval_episodes.csv']:
        with open(file) as source:
            for row in csv.DictReader(source):
                metric=row['metric']
                fold=int(row['fold'])
                i=int(row['instance'])
                assert fold==i%4
                x,y=table[metric,fold]
                p=priors[row['prior']]
                ends=row['endpoints'].split('|')
                mask=list(map(int,row['miss_masks'].split('.')))
                scores=[]
                for j,field in enumerate(['blind','aware','rolling','mixed','stop'][:len(ends)]):
                    idx=list(map(int,ends[j].split('.')))
                    repairs+=sum(k>8 for k in idx)
                    score=sum(p[a]*x[i,a,k] for a,k in enumerate(idx) if not(mask[j]>>a&1))
                    maxerr=max(maxerr,abs(score-float(row[field])))
                    scores.append(sum(p[a]*y[i,a,k] for a,k in enumerate(idx) if k<y.shape[2] and not(mask[j]>>a&1)))
                    coverage+=1
                key=(metric,row['prior'],row['slack'],row['q'],row['early'])
                fresh_scores[key].append(scores)
                if len(scores)==5:
                    alt[metric+'_'+row['prior']].append((scores[1]-scores[0])*100)
                counts[row['task']]=counts.get(row['task'],0)+1
    assert maxerr<1e-10
    out=[]
    for key,all_scores in fresh_scores.items():
        scores=np.mean(all_scores,axis=0)
        assert len(all_scores)==1000
        out.append(dict(zip(['metric','prior','slack','q','early','blind','aware','gain_pp'],[*key,*scores[:2],(scores[1]-scores[0])*100])))
    write('rehearsal_rescore.csv',out)
    return dict(max_error=maxerr,policies_checked=coverage,rows=counts,repairs=repairs,
        fresh_nominal_pp={k:np.mean(v) for k,v in alt.items()},seconds=time.monotonic()-start)
