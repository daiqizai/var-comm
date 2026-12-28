"""Post-replay deeper branch-and-bound audit at the primary charged comparison."""
from evaluate import *
from posterior import branch_bound,utility
def audit_fit(job):
    task,f,loss,s,l,e,t=job
    name=stem(job)
    with np.load(stem((task,f,'exact',s,l,e))+'.npz') as d: C=d['C']
    with np.load(name+'.npz') as d:
        k=list(d['ts']).index(t)
        v=d['values'][k]
    rec=next(r for r in json.loads(read(name+'.json')) if r['loss']==loss and r['ratio']==t)
    start=time.monotonic()
    z,ub,nodes=branch_bound(C,2**(s+e),2**(l-s),t,loss,v,rec['dual'],30000)
    best=utility(C,z,t)
    gap=(ub-best)/best
    row=dict(rec,primal=best,dual=ub,nodes=nodes,seconds=time.monotonic()-start,
             train_utility=best,method='deeper partition B&B',gap=gap,status='certified' if gap<=1e-4 else 'node budget',
             previous_gap=rec['gap'],improvement=best-rec['primal'])
    save(name+'_'+str(t)+'_challenge.json',row)
    if best>rec['primal']+1e-10: np.save(name+'_'+str(t)+'_improved.npy',z)

def run_challenge():
    jobs=[]
    for task,f,loss,e,w in itertools.product(('chartqa','celeba'),range(5),('brier','log'),range(2),WEIGHTS):
        for p in ([.5] if e else [.05,.95]):
            jobs.append((task,f,loss,2,4,e,odds(p,w)))
    parallel(jobs.copy(),audit_fit,12)
    rows=[json.loads(read(stem(j)+'_'+str(j[-1])+'_challenge.json')) for j in jobs]
    write_csv('posterior_challenge.csv',rows)
    print(len(rows),sum(r['gap']<=1e-4 for r in rows),max(r['gap'] for r in rows),
          max(r['improvement'] for r in rows),max(r['previous_gap']-r['gap'] for r in rows))
    with open('solver_gaps.csv') as inp:
        prior=[r for r in csv.DictReader(inp) if r['method']!='deeper partition B&B']
    write_csv('solver_gaps.csv',prior+rows)
if __name__=='__main__':
    cli();run_challenge()
