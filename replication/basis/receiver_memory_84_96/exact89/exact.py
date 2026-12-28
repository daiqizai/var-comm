"""An exact test of the cell-mass characterization with a fixed declaration set.
Independent comparison enumerates set partitions of all undeclared inputs and allocates
the budget via a dynamic program. The formula sorts action cells instead."""
import csv,random,itertools,sys
from fractions import Fraction as F
from pathlib import Path
R=Path(__file__).resolve().parent
def save(name,rows):
    (R/'tables').mkdir(exist_ok=True)
    with (R/'tables'/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def formula(problem,budget):
    spent=0;initial=0;other=[];contested=[]
    for row in problem:
        declared=sum(s for w,y,s in row);spent+=declared+int(declared<len(row))
        vals={}
        for mass,y,s in row:
            if s:initial+=mass
            else:vals[y]=vals.get(y,0)+mass
        choices=sorted(vals.values(),reverse=True)
        if choices:initial+=choices[0]
        (contested if declared else other).extend(choices[1:])
    b=budget-spent
    if b<0:return None
    left=sorted(other,reverse=True)[:b];right=sorted(contested,reverse=True)[:b]
    switch=initial+sum(left)
    joint=initial+sum(sorted(other+contested,reverse=True)[:b])
    # No need to allocate arrays of length b when all candidates already fit.
    alt=sum(max(0,v-(left[b-i-1] if i>=b-len(left) else 0)) for i,v in enumerate(right))
    assert joint-switch==alt
    return joint,switch,alt
def partitions(a):
    if not a:
        yield ()
        return
    x,*rest=a
    for prev in partitions(rest):
        yield ((x,),)+prev
        for i in range(len(prev)):yield prev[:i]+(prev[i]+(x,),)+prev[i+1:]
def exhaustive(problem):
    # Choose an action independently in each erasure cell. A declared row with a
    # single default in the restricted family never needs more than one erasure cell.
    states=[{0:0},{0:0}];examined=0
    for row in problem:
        d=[w for w,_,s in row if s];u=[(w,y) for w,y,s in row if not s]
        cases=[{},{}]
        for split in partitions(u):
            examined+=1;cost=len(d)+len(split)
            best=sum(d)
            for group in split:
                best+=max(sum(mass for mass,t in group if t==y) for y in range(5))
            for j,table in enumerate(cases):
                if j and d and len(split)>1:continue
                table[cost]=max(best,table.get(cost,-1))
        for j in (0,1):
            new={}
            for cost,v in states[j].items():
                for c,b in cases[j].items():new[cost+c]=max(new.get(cost+c,-1),b+v)
            states[j]=new
    return states,examined
def trial():
    rng=random.Random(8901);allrows=[]
    for i in range(500):
        m=rng.randint(1,6);q=rng.randint(2,7);k=rng.randint(2,5)
        data=[]
        for j in range(m):
            typ=rng.randrange(5)
            row=[]
            for z in range(q):
                val=1 if i%11==0 else rng.randrange(17)
                flag=0 if typ<2 else 1 if typ==2 else rng.randrange(2)
                row.append((val,rng.randrange(k),flag))
            data.append(row)
        states,num=exhaustive(data)
        queries=pos=bad=0
        for budget in range(m,m*q+3):
            v=formula(data,budget)
            sol=tuple(max((x for c,x in d.items() if c<=budget),default=-1) for d in states)
            if v is None:
                assert sol==(-1,-1)
                bad+=1
            else:
                assert sol==v[:2]
                pos+=int(v[2]>0)
            queries+=1
        allrows.append(dict(problem=i,m=m,q=q,actions=k,partitions=num,budgets=queries,infeasible=bad,strict=pos,errors=0))
    print('Independent checks',len(allrows),{k:sum(u[k] for u in allrows) for k in ['partitions','budgets','infeasible','strict']})
    save('enumeration',allrows)
def robustness():
    rows=[]
    for q in [6,8,10,12,16,256,65536]:
        h=q//2;g=F(1,2*(q-1));r=F(2*(q-1),q-2)
        price=(1+r)*g;u=F(1,4)
        switch=(u-price/2)/r
        fixed=(h-1)*g/2
        assert fixed>=switch>0
        if q<=256:
            problem=[[(F(1,4*q),0,0) for z in range(q)] for _ in range(2)]
            problem+=[[(F(1,8) if z==0 else g/4,int(z>=h),int(z==0)) for z in range(q)] for _ in range(2)]
            assert formula(problem,8)==(1,1-fixed,fixed)
        for i in [0,1,2,3,4,5,6,7]:
            delta=F(i,100)
            stable=switch-(1+F(2,r))*delta
            rows.append(dict(q=q,tv=float(delta),fixed=str(fixed),same_amount=str(switch),fixed_floor=float(max(0,fixed-2*delta)),
                             matched_floor=float(max(0,stable)),matched_radius=float(switch/(1+F(2,r))),errors=0))
    save('robustness',rows)
    print(rows[-3])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    trial();robustness()
