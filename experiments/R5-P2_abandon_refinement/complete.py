"""Complete zero-mass states using the requested posterior on each fixed book."""
from design import *
from solve import choose
def complete():
    counts={}
    for j in json.loads(read('.cache/jobs.json'))+json.loads(read('.cache/years.json')):
        task,f,loss,s,l,e=j
        if task=='clinc': continue
        path=stem(j)+'.npz'
        with np.load(path) as d: data=dict(d)
        C=data['C']
        A,B=scores(task,loss,*C.shape)
        cnt=0
        for t,v,book in zip(data['ts'],data['values'],data['books']):
            z=choose(book,A,B,1,t)
            change=(z[0]+t*z[1]-v[0]-t*v[1])>1e-8
            assert not change[C>0].any()
            v[:,change]=z[:,change]
            cnt+=int(change.sum())
        if cnt:
            np.savez_compressed(path,**data)
            counts[path]=cnt
    save('completion.json',dict(reassigned_zero_mass_states=sum(counts.values()),by_fit=counts))
if __name__=='__main__':
    cli(); complete()
