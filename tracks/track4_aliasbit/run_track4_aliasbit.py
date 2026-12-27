"""Full paired evaluation. Safe to resume after interruption at a method/SNR boundary."""
import numpy as np
from tune import *
from collections import defaultdict

PAM='Digital_PAM_Index'
CONT='Pure_Continuous_Latent_B'
POST='Pure_Analog_TokenPosterior_B'
FROZEN='AliasBit_FrozenAnalog'
JOINT='AliasBit_JointFT'
ALT='Mismatch_'
SETS={'coco':200,'kodak':24,'imagenet':150}
OUT=Path('raw')
def plan(B):
    # Method -> (network, ordered bits, decoder temperature; zero denotes MAP)
    d=str(B-1)
    cfg={PAM:(None,[],0),CONT:('c'+str(B),[],1),POST:('p'+str(B),[],1)}
    for key in ['IndexMSB','SemanticKMeans','RandomHash','AliasBit_MaxCut']:
        cfg[FROZEN if key.startswith('Alias') else 'Hybrid_'+key]=('p'+d,[key],1)
    cfg[JOINT]=('j'+d,['AliasBit_MaxCut'],1)
    if B==6:
        for name,src in [(FROZEN,'p4'),(JOINT,'j4')]:
            cfg[name+'_2bit']=(src,['AliasBit_MaxCut','Second'],1)
    for name in [POST,JOINT]:
        for suffix,temp in [('_T05',.5),('_MAP',0)]:
            cfg[name+suffix]=(*cfg[name][:2],temp)
    for key in ['RandomHash','Mismatched','AliasBit_MaxCut']:
        cfg[ALT+key]=('r'+d,[key],1)
    return cfg

def jobs():
    for stage in range(3):
        for snr in [2,-4,12,-1,5,8]:
            for B,ch in [(4,'awgn'),(6,'awgn'),(4,'rayleigh')]:
                for name,cfg in plan(B).items():
                    tier=2 if name.startswith(ALT) else int(name.endswith(('_T05','_MAP')))
                    if stage==tier:
                        yield B,ch,snr,name,cfg
def rawpath(B,ch,snr,name):
    return OUT/f'{B}_{ch}_{snr}_{name}.npz'
def channel(B,ch,snr,n):
    rng=torch.Generator(device=D).manual_seed(16000+B*100+snr)
    eps=torch.randn(n,16,16,B,device=D,generator=rng)
    h=torch.ones(n,1,1,1,device=D)
    if ch=='rayleigh':
        # Four contiguous subbands, 64 tokens each. Perfect coherent equalization.
        h=torch.empty(n,4,1,1,device=D).exponential_(generator=rng).sqrt().repeat_interleave(4,1)
    return eps,(10**(-snr/20))/h
def pam(k,B,eps,s):
    # Public scrambling makes Gray words uniform for any source. Per-image RMS
    # normalization enforces exact energy. Demapper assumes nominal PAM levels.
    nb=12//B
    L=1<<nb
    shifts=torch.arange(B,device=D)*nb
    mask=torch.randint(4096,(16,16),generator=torch.Generator(device=D).manual_seed(100+B),device=D)
    gray=((k^mask)[...,None]>>shifts)&(L-1)
    idx=gray^(gray>>1)^(gray>>2)
    rms=math.sqrt((L*L-1)/3)
    tx=unit((2*idx-L+1).float())
    y=tx+s*eps
    demap=((y*rms+L-1)/2).round().long().clamp_(0,L-1)
    return (((demap^(demap>>1))<<shifts).sum(-1)^mask),tx

class Experiment:
    def __init__(self):
        self.E=load('E.pt').cuda()
        self.cuts=load('cuts.pt')
        self.power=json.loads(Path('power.json').read_text())
        self.models={}
        self.x,self.k,self.rgb=[torch.cat(col).cuda() for col in zip(*(load(key+'.pt') for key in SETS))]
        self.rgb=self.rgb.float()/255
        assert len(self.x)==sum(SETS.values())
    def load_vision(self):
        self.v=vae()
        assert torch.equal(self.v.quantize.embedding.weight,self.E)
        self.v.half()
        torch.backends.cudnn.benchmark=True
        torch.backends.cudnn.benchmark_limit=4
        self.ev=ImageEvaluator()
        self.ref=self.ev.dino_features(self.rgb,16)
    def predict(self,B,ch,snr,cfg):
        src,keys,temp=cfg
        E,x,k=self.E,self.x,self.k
        eps,s=channel(B,ch,snr,len(x))
        if src is None:
            top,tx=pam(k,B,eps,s)
            pred=E[top]
        else:
            if src not in self.models:self.models[src]=getnet(src)
            net=self.models[src]
            d=net.d
            n=len(keys)
            pa=1.
            if n:
                b=bits(self.cuts,src.replace('j','p'),keys)
                pb=self.power['j'+str(d)]['pb']
                pa=splitpower(B,n,pb)
            tx=net.encode(x)*math.sqrt(pa)
            if n:tx=torch.cat([tx,b[k]*math.sqrt(pb)],-1)
            y=tx+eps*s
            preds=[];tops=[]
            for r,w in zip(y.split(12),s.split(12)):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    a=net.receive(r[...,:d]/math.sqrt(pa),w/math.sqrt(pa)).float()
                if net.continuous:
                    preds.append(a);tops.append(nearest(a,E))
                else:
                    if n:a.add_((r[...,d:]*math.sqrt(pb)/w.square())@b.T)
                    tops.append(a.argmax(-1))
                    preds.append((a/temp).softmax(-1)@E if temp else E[tops[-1]])
            pred=torch.cat(preds)
            top=torch.cat(tops)
        power=tx.square().mean((1,2,3))
        assert tx.shape[-1]==B and (power-1).abs().max()<1e-5
        stats={'Embedding_MSE':(pred-E[k]).square().mean((1,2,3)),
               'Token_Top1_Acc':(top==k).float().mean((1,2)),'power':power}
        return pred,{key:a.cpu().numpy() for key,a in stats.items()}
    def images(self,pred):
        y=torch.cat([self.v.fhat_to_img(a.permute(0,3,1,2)).float() for a in pred.half().split(11)])*.5+.5
        return self.ev.evaluate(self.rgb,y,self.ref,batch_size=16)

@torch.no_grad()
def main():
    setup()
    OUT.mkdir(exist_ok=True)
    exp=Experiment()
    t=time.time()
    pending=[job for job in jobs() if not rawpath(*job[:4]).exists()]
    if not pending:return
    buffers=[]
    Path('latent').mkdir(exist_ok=True)
    for j,(B,ch,snr,name,cfg) in enumerate(pending):
        path=rawpath(B,ch,snr,name)
        pred,stats=exp.predict(B,ch,snr,cfg)
        assert torch.isfinite(pred).all()
        buffers.append((path,pred.cpu().half(),stats))
        np.savez(Path('latent')/path.name,**stats)
        if j%20==0:print('latents',j,len(pending),mb(),time.time()-t)
    del pred
    torch.cuda.empty_cache()
    exp.load_vision()
    for j,(path,pred,stats) in enumerate(buffers):
        start=time.time()
        stats.update(exp.images(pred.cuda()))
        assert all(np.isfinite(v).all() for v in stats.values())
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,**stats)
        tmp.replace(path)
        print(j+1,len(pending),path,round(stats['psnr'].mean(),3),round(stats['lpips_alex'].mean(),4),
              'peak MiB',mb(),'seconds',round(time.time()-start,2),round(time.time()-t,1))
if __name__=='__main__':main()
