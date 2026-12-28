from prep import *
from functools import lru_cache
from scores import samples
POINTS=(0,8,16,20,24,26,28,30,31,32)
PROFILES=((1,4,'dynamic'),(1,4,'passive'),(1,1,'dynamic'),(2,4,'dynamic'),(3,4,'dynamic'),(4,4,'dynamic'))
def limits(q,part,two=False):
    full=LIMIT*part//32
    left=LIMIT-full
    cap=[]
    for j in range(1,q):
        n=left if two or j==q-1 else (left+1)//2
        cap.append(n);left-=n
    assert sum(cap)+full==LIMIT and all(a>=b for a,b in zip(cap,cap[1:]))
    return np.r_[full,full+np.cumsum(cap)].astype('i8')
def choice(d,part,two=False):
    order=d['order'];q=order.shape[1];r=d['rank']
    cuts=limits(q,part,two)
    ok=d['full']<cuts[0]
    size=1+(r[:,None]<np.diff(cuts)).sum(1)
    rows=np.arange(len(r))
    # Sender prefers the highest joint score among the decodable classes.
    pref=np.argsort(d['preference'],axis=1)
    p=np.take_along_axis(pref,order,axis=1)
    select=np.where(np.arange(q)[None,:]<size[:,None],p,q+1).argmin(1)
    pred=np.where(ok,d['preference'][:,0],order[rows,select])
    return cuts,ok,select,pred
def send(d,part,two):
    cuts,ok,act,pred=choice(d,part,two)
    out=np.zeros((len(ok),8),'u1')
    x=d['x'];echo=(np.arange(len(ok))%128).astype('u1')
    legacy=np.c_[128|echo,x[:,6:8],x[:,2:6],x[:,8]]
    out[:]=legacy
    change=(~ok)&(act>0)
    packed=change|ok
    msg=np.where(ok,d['full'],d['rank']+cuts[np.maximum(0,act-1)])
    assert np.all(msg[packed]<LIMIT)
    out[packed,0]=echo[packed];out[packed,1:7]=bytes48(msg[packed])
    return out,legacy,ok,pred
def receive(oldbook,fullbook,wire,anchor,echo,cuts):
    # This routine gets no original source words, encoder decisions or extra records.
    assert (wire[:,0]&127==echo).all()
    out=wire.copy();packed=wire[:,0]<128
    msg=toint(wire[:,1:7]);has=packed&(msg<cuts[0]);decision=packed&~has
    option=np.zeros(len(wire),int)
    option[decision]=np.searchsorted(cuts,msg[decision],side='right')
    assert (option[decision]>0).all() and (option<len(cuts)).all()
    raw=oldbook.invert(anchor[decision],msg[decision]-cuts[option[decision]-1])
    observed=fullbook.invert(anchor[has],msg[has])
    out[packed,0]|=128
    for a,x in [(has,observed),(decision,raw)]:out[a,1:7]=np.c_[x[:,6:8],x[:,2:6]]
    return out,has,observed[:,14:],option
def check(src,d):
    ans=[]
    for g in stream(src):
        f=g['fold'];s=g['seed'];tr=~g['te']
        ix=(d['fold']==f)&(d['seed']==s)
        a={k:v[ix] for k,v in d.items() if k!='people'}
        assert np.array_equal(a['x'],g['x'][~tr])
        old=Book(model(g['x'][tr],g['p'][tr],'context',False))
        full=Book(model(g['x'][tr],g['p'][tr],'context',True))
        q=a['order'].shape[1];u=a['x']
        for k,two in [(0,False),(24,False),(24,True),(31,False),(32,False)]:
            out,legacy,ok,pred=send(a,k,two)
            cuts=limits(q,k,two)
            restored,present,z,opt=receive(old,full,out,u[:,:2],legacy[:,0]&127,cuts)
            assert np.array_equal(restored,legacy) and np.array_equal(ok,present)
            assert np.array_equal(z,u[present,14:])
            pred0=np.where(present,a['preference'][:,0],a['order'][np.arange(len(u)),opt])
            assert np.array_equal(pred,pred0)
            # All interval boundaries and their immediate neighbors.
            vals=np.unique(np.clip(np.r_[cuts-1,cuts,cuts+1],0,LIMIT-1))
            wire=np.zeros((len(vals),8),'u1');wire[:,1:7]=bytes48(vals)
            anch=np.resize(np.array([0,255,85,170,147,66],'u1'),(len(vals),2))
            recover,yes,ex,ch=receive(old,full,wire,anch,wire[:,0],cuts)
            restored_x=np.zeros((len(vals),16),'u1')
            restored_x[:,:2]=anch;restored_x[:,2:6]=recover[:,3:7];restored_x[:,6:8]=recover[:,1:3]
            restored_x[yes,14:]=ex
            assert np.array_equal(full.rank(restored_x[yes]),vals[yes])
            assert np.array_equal(old.rank(restored_x[~yes])+cuts[ch[~yes]-1],vals[~yes])
            ans.append(dict(source=src,fold=f,seed=s,parts=k,two=int(two),tests=len(u),
                          raw=int((~present&(opt==0)).sum()),records=int(present.sum()),actions=int((opt>0).sum()),
                          edges=len(vals),errors=0))
    return ans
def boot(a,n):
    # Columns are mixed records, full records, then triplets (both,D only,Z only).
    rows=samples(len(n))
    x=rows@a/(rows@n)[:,None]
    k=np.divide(x[:,0],x[:,1],out=np.zeros(len(x)),where=x[:,1]>0)
    diff=x[:,[2,5]]-x[:,[3,6]]-(x[:,[4,7]]-x[:,[3,6]])*k[:,None]
    return np.quantile(diff,[.025,.975],axis=0)
def stats(base,r,t,part,two,info):
    ids,index,n,w=t
    num=n.sum();v=w.mean(1)
    pz,pd=r['endz'],r['endd']
    truth=r['y'];target=r['preference'][:,0];old=r['order'][:,0]
    cuts,ok,act,pred=choice(r,part,two)
    f=r['full']<LIMIT;nd=pred==target;ny=pred==truth
    values=np.column_stack([ok,f,nd,pd==target,pz==target,ny,pd==truth,pz==truth]).astype(float)
    a=np.array([bins(v*col,index) for col in values.T]).T
    b=w.T@values
    x=a.sum(0)/num;assert np.allclose(x,b.mean(0)/num)
    ratio=x[0]/x[1]
    interp=x[[3,6]]+ratio*(x[[4,7]]-x[[3,6]])
    diff=x[[2,5]]-interp
    loo=boot(a,n);link=boot(b,np.full(10,num))
    oldmatch=v@(old==target)/num
    oldtrue=v@(old==truth)/num
    pair=v@(r['pair']==truth)/num
    obs=v@(truth>=0)/num
    m=dict(**base,parts=part,two=int(two),people=len(n),total=num,opportunity=v.sum()/num,labeled=obs,
          z=x[0],z_full=x[1],fraction=ratio,matched=x[2],d_only=x[3],z_only=x[4],old_match=oldmatch,
          mix_match=interp[0],match_gain=diff[0],lo=loo[0,0],hi=loo[1,0],link_lo=link[0,0],link_hi=link[1,0],
          correct=x[5],d_true=x[6],z_true=x[7],old_true=oldtrue,pair=pair,
          mix_true=interp[1],true_gain=diff[1],true_lo=loo[0,1],true_hi=loo[1,1],true_link_lo=link[0,1],true_link_hi=link[1,1],
          true_vs_old=x[5]-oldtrue,true_vs_pair=x[5]-pair,agreement=x[2]*num/v.sum(),
          correction=(x[2]-oldmatch)/(x[3]-oldmatch),unmatched=v.sum()/num-x[2],
          recovered_needed=(v@(nd&(old!=target)))/num,dropped=(v@(~nd&(old==target)))/num)
    assert m['dropped']==0
    for tag,y1,y2 in [('pair',ny,r['pair']==truth),('old',ny,old==truth)]:
        score=bins(v*(y1.astype(float)-y2),index)
        m[tag+'_lo'],m[tag+'_hi']=ci(score,n)
    if info is not None:
        for scope,h,den,idx in [('person',a,n,ids),('trial',b,np.full(len(b),num),np.arange(1,len(b)+1))]:
            for which,row,total in zip(idx,h,den):
                info.append(dict(**base,parts=part,scope=scope,idx=which,n=total,
                                 **dict(zip('z z_full matched d_only z_only correct d_true z_true'.split(),row/total))))
    return m
def evaluate():
    ans=[];units=[];checks=[]
    for src in SOURCES:
        r=dict(np.load(CACHE71/(src+'.npz')))
        checks+=check(src,r)
        r['endz']=choice(r,32)[3];r['endd']=choice(r,0)[3];r['pair']=choice(r,0,True)[3]
        for tq,c,pol in PROFILES:
            base=dict(source=src,task=tq,cache=c,policy=pol)
            trial=weights_for(r,tq,c,pol)
            main=(tq,c,pol)==PROFILES[0]
            for part in POINTS if main else [24]:
                ans.append(stats(base,r,trial,part,False,units if main and part==24 else None))
            if main:ans.append(stats(base,r,trial,24,True,None))
        print('checked',src,flush=True)
    for f,a in [('checks',checks),('summary',ans),('units',units)]:write(D/(f+'.csv'),a)
if __name__=='__main__':evaluate()
