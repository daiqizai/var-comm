"""Test the compact inverse on every archived stream and on independent adversarial synthetic words."""
from pathlib import Path
import sys,ctypes,hashlib,collections,csv,itertools,random
import numpy as np
so,output=map(Path,sys.argv[1:3])
run=ctypes.CDLL(str(so.resolve())).validate
run.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*8;run.restype=ctypes.c_int
output.mkdir(exist_ok=True,parents=True)
def save(name,rows):
    with (output/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def invoke(d):
    times=np.full(len(d['wire']),0,'u8')
    arr=[d[key] for key in ['cuts','decl','alt','wire','old','z','rank']]+[times]
    n,q=len(times),len(d['cuts'])
    for data,size,dtype in zip(arr,[q,256,128*(q-1),8*n,8*n,2*n,n,n],['u8','u1','u1','u1','u1','u1','i4','u8']):
        assert data.flags.c_contiguous and data.size==size and data.dtype==dtype
    r=run(n,q,*(t.ctypes.data for t in arr))
    assert r==0,r
    return times
def reference(model,rank):
    # Python-integer suffix counts, with no in-place shares or truncation.
    coeff=[{0:1}]
    for line in model[::-1]:
        v=collections.Counter()
        for c in line:
            for s,n in coeff[-1].items():v[int(c)+s]+=n
        coeff.append(v)
    assert sum(coeff[-1].values())==len(model[0])**16
    for total,num in sorted(coeff.pop().items()):
        if rank<num:break
        rank-=num
    result=[]
    for line in model:
        suffix=coeff.pop()
        for i,cost in enumerate(line):
            n=suffix.get(total-int(cost),0)
            if rank<n:result.append(i);total-=int(cost);break
            rank-=n
    assert total==rank==0 and len(result)==16
    return result
def edge_case(decl,alt,cuts,positions):
    words=[];old=[];zs=[];idx=[]
    for i,addr in enumerate(positions):
        e=i%128;last=(77*i+123)%256
        j=next(k for k,v in enumerate(cuts) if addr<int(v))
        raw=int(addr)-(int(cuts[j-1]) if j else 0)
        assignment=reference(alt[j-1] if j else decl,raw)
        cols=[sum(((v>>shift)&1)<<(15-i) for i,v in enumerate(assignment)) for shift in range(2 if j else 3,-1,-1)]
        x,y,p=cols[:3];z=0 if j else cols[-1]
        words.append(bytes([e])+int(addr).to_bytes(6,'big')+bytes([last]))
        old.append(bytes([e+128])+b''.join(r.to_bytes(2,'big') for r in (p,x,y))+bytes([last]))
        zs.append(z.to_bytes(2,'big'));idx.append(j or -1)
    for e in [0,1,127]:
        words.append(bytes([128+e,255,0,1,2,3,4,254]));old.append(words[-1])
        zs.append(bytes(2));idx.append(0)
    def raw(z):return np.frombuffer(b''.join(z),dtype='u1').reshape(len(z),-1)
    return dict(wire=raw(words),old=raw(old),z=raw(zs),rank=np.array(idx,'i4'),cuts=cuts,decl=decl,alt=alt)
def endpoints(cuts):
    z=sorted(set([0]+[int(x) for x in cuts]))
    return sorted(set(y for i,j in zip(z,z[1:]) for y in [i,(i+j)//2,j-1]))
def test():
    seed=np.random.default_rng(10900);m=1<<48;out=[]
    for k in range(24):
        q=[2,5,19,7][k%4]
        typ=['zero','max','extrema','random','sparse','constant'][k%6]
        def fill(shape):
            if typ=='zero':return np.zeros(shape,'u1')
            if typ=='max':return np.full(shape,64,'u1')
            if typ=='extrema':return seed.integers(0,2,shape,'u1')*64
            if typ=='sparse':
                r=np.full(shape,64,'u1');r[...,0]=0;return r
            if typ=='constant':return np.full(shape,k,'u1')
            return seed.integers(0,65,shape,'u1')
        cuts=np.sort(np.r_[seed.integers(0,m,size=q-1),m]).astype('u8')
        if q>2:cuts[1]=cuts[0]
        if k==0:cuts[0]=m
        if k==1:cuts[:-1]=0
        d=edge_case(fill((16,16)),fill((q-1,16,8)),cuts,endpoints(cuts))
        invoke(d);out.append(dict(case=k,kind=typ,actions=q,packets=len(d['rank']),errors=0))
    save('synthetic',out);print('Independent Python-integer cases:',sum(t['packets'] for t in out),flush=True)
def measured(build,mode):
    report=[];bench=collections.defaultdict(list)
    audit=list(csv.DictReader((build/'reports/audits.csv').open()))
    assert len(audit)==72
    for row in audit:
        s,f,k,c=[row[r] for r in ('source','fold','target','code')]
        d=dict(np.load(build/'cache'/f'stream_{s}_{f}_{k}_{c}.npz'))
        assert hashlib.sha256(d['wire'].tobytes()).hexdigest()==row['wire_sha256']
        assert np.array_equal(d['wire'][:,0]&127,np.arange(len(d['wire']))%128)
        q=len(d['cuts'])
        if mode=='bench':
            if k!='local' or c!='joint':continue
            rng=np.random.default_rng(10901+int(f))
            ids=rng.choice(len(d['wire']),min(2048,len(d['wire'])),replace=False)
            choose={a:(v if a in ['cuts','decl','alt'] else v[ids]) for a,v in d.items()}
            invoke(choose)
            times=np.concatenate([invoke(choose) for _ in range(5)])
            codes=np.tile(choose['rank'],5)
            for label,ii in [('total',codes<100),('literal',codes==0),('record',codes<0),('alternative',codes>0)]:
                bench[s,label].append(times[ii])
            continue
        invoke(d)
        # Check the actual interval edges with an independent suffix enumeration on native models.
        edges=edge_case(d['decl'],d['alt'],d['cuts'],endpoints(d['cuts']))
        invoke(edges)
        report.append(dict(source=s,fold=f,target=k,code=c,packets=len(d['wire']),edge_packets=len(edges['wire']),
             errors=0,scratch=7688,model_bytes=d['cuts'].nbytes+d['decl'].nbytes+d['alt'].nbytes,prior_bytes=row['table_bytes']))
        print(s,f,k,c,len(d['wire']),flush=True)
    if mode=='bench':
        for (s,label),segments in bench.items():
            us=np.concatenate(segments)/1000
            if len(us):
                med,p95,p99=np.quantile(us,[.5,.95,.99])
                report.append(dict(source=s,type=label,packets=len(us),median_us=med,p95_us=p95,p99_us=p99))
        save('timing',report)
    else:save('decoder',report)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable Python assertions.')
    if len(sys.argv)==3:test()
    elif len(sys.argv)==5:measured(Path(sys.argv[3]),sys.argv[4])
    else:raise ValueError('Arguments: shared library path, output directory, optionally build directory and full or bench.')
