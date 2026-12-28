"""Input compilation is independent of targets. CPU references never enter GPU state."""
import ast,re,json
import torch
from guard import dev

names='Alice Bob Claire Dave Eve Fred Gertrude'.split()
def shuffle(r):
    text,opts=r['input'].split('Options:')
    options=[s[4:] for s in opts.strip().splitlines()]
    parts=text.split(': ')[1].split('.\n')[0].replace(', and ',', ').split(', ')
    init=[]
    for name,s in zip(names,parts):
        assert s.startswith(name+' ')
        init.append(next(i for i,v in enumerate(options) if s.endswith(' '+v)))
    assert sorted(init)==list(range(7))
    moves=re.findall(r'(?:First|Then|Finally), (\w+) and (\w+)',text)
    assert len(moves)==7
    query=names.index(text.split('At the end of the ')[-1].split(', ')[1].split()[0])
    ref=init.copy()
    matrices=[]
    for x,y in moves:
        i,j=names.index(x),names.index(y)
        ref[i],ref[j]=ref[j],ref[i]
        p=list(range(7))
        p[i],p[j]=j,i
        matrices.append(p)
    return init,matrices,(ref,query,r['target'])

def arith(r):
    vals,program=[],[]
    def visit(x):
        if isinstance(x,ast.BinOp):
            l,h=visit(x.left),visit(x.right)
            program.append([l,h,[ast.Add,ast.Sub,ast.Mult].index(type(x.op))])
            return 7+len(program)
        vals.append(ast.literal_eval(x))
        return len(vals)-1
    assert visit(ast.parse(r['input'].split('=')[0].strip(),mode='eval').body)==14
    assert len(vals)==8 and len(program)==7
    return vals,program,int(r['target'])

class Machine:
    def __init__(self,index,device='cuda'):
        self.shuf=index==0
        self.rows=json.loads(dev[index].read_text())
        assert len(self.rows)==150
        vals,prog,self.refs=zip(*map(shuffle if self.shuf else arith,self.rows))
        self.N=7 if self.shuf else 8
        self.eye=torch.eye(7,device=device)
        if self.shuf:
            self.inputs=self.eye[torch.tensor(vals,device=device)]
            self.program=self.eye[torch.tensor(prog,device=device)]
            self.code=torch.cat([self.eye,-self.eye],1)
        else:
            self.inputs=torch.tensor(vals,device=device,dtype=torch.float64)
            # two address selectors and a one-hot op per binary reduction
            p=torch.tensor(prog,device=device)
            self.program=torch.cat([torch.eye(15,device=device,dtype=torch.float64)[p[:,:,:2]].flatten(2),
                                     torch.eye(3,device=device,dtype=torch.float64)[p[:,:,2]]],2)
    def step(self,state,instruction,k):
        if self.shuf:
            routed=torch.bmm(instruction,state)
            return torch.relu(routed @ self.code) @ self.code.T
        if k==0: # lift signed literals to the reduction register file
            return torch.cat((state.clamp_min(0)-(-state).clamp_min(0),torch.zeros_like(state[:,:7])),1)
        a,b=torch.bmm(instruction[:,:30].reshape(-1,2,15),state.unsqueeze(2)).squeeze(2).unbind(1)
        state[:,7+k]=(torch.stack([a+b,a-b,a*b],1)*instruction[:,30:]).sum(1)
        return state
    def verify(self,z,i,k):
        if self.shuf:
            got=z.argmax(-1).tolist()
            ref,q,t=self.refs[i]
            ok=f'({chr(65+got[q])})'==t
            return int(got==ref and ok),int(ok),got
        ans=z[-1].item()
        return int(k==8 and ans==self.refs[i]),0,ans
    def curves(self):
        out=[]
        for i,x in enumerate(self.inputs):
            z=x[None].clone()
            for k in range(self.N+1):
                if k:
                    z=self.step(z,self.program[i:i+1,max(0,k-1-int(not self.shuf))],k-1)
                out.append((self.rows[i]['id'],i,k,*self.verify(z[0],i,k)))
        return out
