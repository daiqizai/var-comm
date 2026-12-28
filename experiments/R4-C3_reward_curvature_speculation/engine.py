from data import *
F=C.c_double
class Trace(C.Structure):
    _fields_=[(k,F) for k in ('setup','forecast','tail','repair')]+[('cost',F*128)]
class Model(C.Structure):
    _fields_=[(k,F*4) for k in ('arrival','med','prior')]+[(k,F) for k in ('price','setup','overhead')]+[
        ('sample',Trace*5),('curve',(F*80)*4)]+[(k,F*80) for k in ('source','steps','edit')]+[
        ('count',F),('N',F),('repair_value',F*81)]
def build():
    subprocess.run(['g++','-std=c++17','-fPIC','-shared','-O3','-march=native','planner.cpp','-o','.cache/plan.so'],check=True)
    lib=C.CDLL('./.cache/plan.so')
    lib.replay.argtypes=[C.POINTER(Model),C.POINTER(Trace),F,F,F]+[C.c_int]*5+[C.POINTER(F)]
    lib.replay.restype=None
    lib.optimize.argtypes=[C.POINTER(Model),F,F,F,C.POINTER(F)]
    lib.benchmark.argtypes=[C.POINTER(Model),F]
    lib.benchmark.restype=F
    return lib
def fit(data,s,task):
    train=[r for r in data if int(r['session'])!=s]
    b=np.concatenate([r['b'] for r in train])
    c=np.concatenate([r['c'] for r in train])
    med=np.array([np.median(c[b==k]) for k in range(1,5)])
    repair=np.median([int(r['repair_ns']) for r in train if int(r['repair_ns'])])
    def trace(r):
        t=Trace()
        t.setup=int(r['setup_ns'])
        t.forecast=int(r['forecast_ns'])
        t.tail=int(r['decode_ns'])+int(r['stop_ns'])
        t.repair=int(r['repair_ns']) or repair
        residual=r['c']/med[r['b']-1]
        # Keep the trace's ordered latency shocks. Continue past its end
        # with the run's own median speed, never new marginal draws.
        scale=np.pad(residual,(0,32-len(residual)),constant_values=np.median(residual))
        t.cost[:]=(scale[:,None]*med).ravel()
        return t
    m=Model()
    m.med[:]=med
    m.arrival[:]=dl[task][1]
    m.setup=np.median([int(r['setup_ns']) for r in train])
    m.price=np.median([int(r['forecast_ns']) for r in train])
    m.N=7 if task=='shuffle' else 8
    ranked=sorted(train,key=lambda r:np.mean(r['c']/med[r['b']-1]))
    paths=[ranked[i] for i in [80,240,400,560,720]]
    m.sample[:]=list(map(trace,paths))
    fit_info=dict(med=med,repair=repair,forecast=m.price,setup=m.setup,
                  train_paths=[(int(r['session']),int(r['episode'])) for r in paths])
    return m,fit_info,list(map(trace,data[s*200:s*200+200]))
def assign(m,prior,info,means):
    m.count=len(info)
    m.prior[:]=prior
    for i in range(4): m.curve[i][:len(info)]=means[i]
    envelope=np.zeros((9,9))
    for i,(d,k,edit) in enumerate(info):
        m.source[i],m.steps[i],m.edit[i]=d,k,edit
        if d: envelope[d:,k+edit:]=np.maximum(envelope[d:,k+edit:],means[0,i])
    m.repair_value[:]=envelope.ravel()
def causal(lib,m,path,D):
    # Swap every possible future packet time and independently select
    # alternative true actions. Compare all decisions strictly before min T.
    checks=0
    for policy in range(5):
        for signal in [0,1]:
            spines=[]
            for ti in range(4):
                z=(F*100)()
                lib.replay(m,path,D,.5,.85,ti,signal,1,policy,int(policy==1),z)
                spines.append([(z[57+i],z[16+i]) for i in range(int(z[56]))])
            for u,v in [(i,j) for i in range(4) for j in range(i+1,4)]:
                cutoff=m.arrival[u]
                a=[x for x in spines[u] if x[0]<cutoff]
                b=[x for x in spines[v] if x[0]<cutoff]
                assert a==b
                checks+=len(a)
    return checks
def parity():
    import runpy
    sch=runpy.run_path(str(R2/'scheduler.py'))
    toy=sch['toy']()
    p=np.linspace(0,1,101)
    u=np.zeros((101,4,4)); u[:,:,3]=.25
    vals,plans,_=sch['solve']([1],6,np.array([p,1-p]).T,u,(4,5))
    err=0
    for i,spine in enumerate(plans):
        total=0
        for t,w in [(4,p[i]),(5,1-p[i])]:
            for a in range(4):
                prev=(0,)*4
                for at,d in spine:
                    assert all(0<=x-y<=1 for x,y in zip(d,prev)) and sum(d)-sum(prev)<=1
                    prev=d
                    if at>=t:break
                total+=w*.25*(d[a]+6-at>=3)
        err=max(err,abs(total-vals[i]),abs(total-max(.25+.75*p[i],.5+.25*p[i])))
    assert err<1e-9
    return dict(toy=toy,independent_error=err)
