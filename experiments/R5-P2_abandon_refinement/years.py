"""Restrict the secondary sensitivity to columns with explicit endpoint years."""
from design import *
def years():
    with open('chartqa_filter.csv') as inp:
        names={r['file'] for r in csv.DictReader(inp) if r['aligned_multicol']=='True' and r['year_headers']=='True'}
    with np.load('.cache/chartqa_growth.npz') as d:
        take=np.isin(d['ids'],list(names))
        ids,a,b=[d[x][take] for x in ('ids','a','b')]
    fold=split(len(ids)); task='chartqa_years'
    np.savez('.cache/'+task+'.npz',ids=ids,fold=fold,a=a,b=b,m=4,n=24)
    jobs=[]
    for f in range(5):
        C=np.bincount((24*a+b)[fold!=f],minlength=96).reshape(4,24)
        for s,l in RATES['chartqa']:
            for e in (0,1): jobs.append((task,f,'exact',s,l,e,C))
    save('.cache/years.json',[j[:6] for j in jobs])
    parallel(jobs,calculate,6)
if __name__=='__main__':
    cli(); years()
