from engine import *
from numpy.lib.stride_tricks import sliding_window_view
def pairs():
    with np.load(BASE/'evidence/shared.npz') as d,np.load(BASE/'evidence/wall_shared.npz') as z,np.load(BASE/'evidence/attempts.npz') as a:
        t=z['time'];trial=z['run'];seg=d['seg'];link=d['link'];n=a['tries'];r=a['rx']
        assert ((r<=1)|(r==n)).all() and np.array_equal(r==n,d['y']>0)
        values=np.where(r==n,1,np.where(r>0,n,9))
    start=np.r_[0,np.flatnonzero(seg[1:]!=seg[:-1])+1,len(seg)]
    assert max(n)==4
    groups={}
    for i,j in zip(start,start[1:]):
        if j-i<3:continue
        tm=t[i:j];key=int(trial[i]),int(link[i])
        ticks=np.arange(np.ceil(tm[0]),np.floor(tm[-3])+1)
        ix=np.searchsorted(tm,ticks)+i+1
        assert np.all(t[ix+1]-ticks<6)
        tr,te,cost=groups.setdefault(key,([],[],[]))
        a=np.column_stack((values[ix],values[ix+1]))
        tr.append(a[t[ix+1]<800])
        sel=ticks>=900
        if sel.sum()>=769:
            te.append(sliding_window_view(a[sel],769,axis=0)[:,:,::6].transpose(0,2,1))
            cost.append(sliding_window_view((n[ix]+n[ix+1])[sel],769)[:,::6])
    return {k:(np.vstack(x),np.vstack(y),np.vstack(w)) for k,(x,y,w) in sorted(groups.items())}
def mask(x,t):
    return (x[...,0]<=t).astype('u1')+2*(x[...,1]<=t).astype('u1')
def main():
    source=pairs()
    old={}
    for n in (53,55,56):
        old[n]={int(x['cap']):x for x in read(BASE/'evidence'/('prev'+str(n)+'.csv')) if x['group']=='late'}
    tw=terms(True)[1]
    rows=[];summary=[];by_link=[]
    for t in range(1,5):
        for k in range(t,5):
            by={};sizes={}
            for (trial,link),(train,test,cost) in source.items():
                e,l=mask(test,t),mask(test,k)
                s=score(e,l,raw(mask(train,t)),raw(mask(train,k)),True)
                s.update(reply_attempts=cost.mean(0)@tw)
                dif(s)
                by_link.append(dict(task=t,cache=k,trial=trial,link=link,n=len(test),**s))
                by.setdefault(trial,[]).append(s);sizes.setdefault(trial,[]).append(len(test))
            vec=[]
            for trial in by:
                r=avg(by[trial],sizes[trial]);vec.append(r)
                rows.append(dict(task=t,cache=k,trial=trial,n=sum(sizes[trial]),**r))
            a=aggregate(vec,58001)
            if t==k:
                for q,c,j in [(53,'extra','dynamic'),(53,'fixed_active','fixed_active'),(53,'fixed_passive','fixed'),
                        (55,'disjoint','upper'),(55,'unrestricted','upper_any'),(56,'robust','old'),(56,'matched','matched')]:
                    assert abs(float(old[q][k][c])-a[j])<1.e-6,(t,k,q,c,j,a[j],old[q][k][c])
            assert abs(a['primary']-float(old[53][t]['primary']))<1.e-7
            assert abs(a['primary_late']-float(old[53][k]['primary']))<1.e-7
            summary.append(dict(task=t,cache=k,n=sum(sum(s) for s in sizes.values()),**a))
            print(t,k,' '.join(f'{j}={a[j]:.4f}' for j in ['matched','priority_gain','dynamic_gain','dynamic_fixed','old_lost','upper_any_fixed']))
    write(BASE/'tables/summary.csv',summary);write(BASE/'tables/trials.csv',rows);write(BASE/'tables/links.csv',by_link)
if __name__=='__main__':main()
