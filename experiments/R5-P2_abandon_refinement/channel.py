"""Receiver knows its own previous delivered length. Check hidden feedback flips too."""
from evaluate import *
def unpack(v,book,A,B,P,L):
    m,n=book.shape
    # Pair indices are not sent. Encode each selected leaf by its nested binary address.
    aa=[]; bb=[]
    for a in range(m):
        leaves=list(np.flatnonzero(book[a]))
        for j in range(0,len(leaves),L):
            aa.append(a)
            bb.extend((leaves[j:j+L]+[leaves[j]]*L)[:L])
    aa=np.array((aa+[aa[0]]*P)[:P]); bb=np.array((bb+[bb[0]]*(P*L))[:P*L])
    good=(A[:,aa.repeat(L)][:,None,:]==v[0,:,:,None])&(B[:,bb][None,:,:]==v[1,:,:,None])
    assert good.any(2).all()
    return good.argmax(2),aa,bb
def test_rx():
    rows=[];raw=[]
    for task in ['chartqa','celeba']:
        with np.load('.cache/'+task+'.npz') as d:
            fold,a,b,ids=[d[k] for k in ('fold','a','b','ids')]
        for loss in (['exact','hamming','kendall'] if task=='chartqa' else ['exact','hamming']):
            for f in range(5):
                test=fold==f
                i,j=a[test],b[test]
                with np.load(stem((task,f,loss,2,4,0))+'.npz') as data:
                    lookup=dict(zip(data['ts'],zip(data['values'],data['books'])))
                    A,B=scores(task,loss,*data['C'].shape)
                with np.load(stem((task,f,loss,2,4,1))+'.npz') as data:
                    plus=dict(zip(data['ts'],data['values']))
                for w in WEIGHTS:
                    def joint(v):
                        return (v[0,i,j]+w*v[1,i,j])/(1+w)
                    ub=joint(lookup[w][0]); ub1=joint(plus[w])
                    for r in RHO:
                        clean=[lookup[odds(p,w)][0] for p in (round(1-r,2),r)]
                        ncode=[unpack(*lookup[odds(posterior(p,.03),w)],A,B,4,4) for p in (1-r,r)]
                        shared=np.zeros(len(i)); hidden=shared.copy()
                        for x,y,z in itertools.product(range(2),repeat=3):
                            coef=(r if x==y else 1-r)*(.97 if z==x else .03)*(w if y else 1)/(1+w)
                            word=ncode[z][0][i,j]
                            for out,idx in ((shared,z),(hidden,x)):
                                out+=coef*(B[j,ncode[idx][2][word]] if y else A[i,ncode[idx][1][word//4]])
                        # Permute the observed flags within the paired run into
                        # exactly 1000 zeros and 1000 ones for each current state.
                        current=np.repeat([0,1],2000)
                        signal=np.concatenate([np.repeat([y,1-y],[round(2000*r),round(2000*(1-r))]) for y in (0,1)])
                        perm=np.argsort(signal,kind='stable')[np.arange(4000).reshape(2,-1).T.ravel()]
                        observed=signal[perm]
                        counts=np.bincount(2*current+observed,minlength=4)
                        assert (counts==1000).all() and np.unique(perm).size==4000
                        known=np.zeros(len(i)); naive=known.copy()
                        for y,z in itertools.product(range(2),repeat=2):
                            mul=counts[2*y+z]/2000*(w if y else 1)/(1+w)
                            known+=mul*lookup[w][0][y,i,j]
                            naive+=mul*clean[z][y,i,j]
                        assert np.allclose(known,ub)
                        # previous state 1. Short and long success under its selected policy.
                        for h,uid in enumerate(ids[test]):
                            raw.append([task,loss,w,r,uid,f,shared[h],hidden[h],ub1[h],known[h]-ub[h],
                                        naive[h]-ub[h],clean[1][0,i[h],j[h]],clean[1][1,i[h],j[h]]])
    cols=['task','loss','wB','rho','unit','fold','shared_flip','hidden_flip','blind_plus1','permuted_refit_gain',
          'permuted_frozen_gain','prev1_A','prev1_B']
    with open('channel_checks_per_unit.csv','w') as out:
        writer=csv.writer(out); writer.writerow(cols); writer.writerows(raw)
    for key,sub in itertools.groupby(sorted(raw,key=lambda x:x[:4]),key=lambda x:x[:4]):
        mat=np.array([z[6:] for z in sub])
        row=dict(zip(cols[:4],key)); row.update(zip(cols[6:],mat.mean(0)))
        row.update(hidden_switch=row['hidden_flip']-row['blind_plus1'],n=len(mat))
        rows.append(row)
    write_csv('channel_checks.csv',rows)
if __name__=='__main__':
    cli(); test_rx()
