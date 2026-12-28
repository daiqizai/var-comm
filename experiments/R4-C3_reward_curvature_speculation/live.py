from guard import *
import csv,random,statistics,subprocess,math,struct,signal
from symbolic import Machine
import torch,diffusers,transformers
from diffusers import UNet2DConditionModel,AutoencoderKL,DDIMScheduler
from transformers import CLIPTextModel,CLIPTokenizer
clock=time.perf_counter_ns
sync=torch.cuda.synchronize
cfg=json.loads(Path('protocol.json').read_text())
profile=json.loads((R2/'gpu_latency_profile.json').read_text())
assert profile['seeds']==list(range(48))
assert json.loads((R2/'summary.json').read_text())['mode']=='dev'
rand=random.Random(cfg['seed'])
record['rng']=cfg['seed']
def dump(name,d):
    Path(name+'.json').write_text(json.dumps(d,indent=2))

class Renderer:
    N=8
    def __init__(self):
        path=CK/'sd15_fp16'
        def load(cls,name):
            return cls.from_pretrained(str(path/name),torch_dtype=torch.float16,local_files_only=True).eval().to('cuda')
        tok=CLIPTokenizer.from_pretrained(path/'tokenizer',local_files_only=True)
        enc=CLIPTextModel.from_pretrained(path/'text_encoder',dtype=torch.float16,local_files_only=True).eval().cuda()
        self.bank=enc(tok(profile['prompts'],padding='max_length',max_length=77,return_tensors='pt').input_ids.cuda())[0]
        self.net=load(UNet2DConditionModel,'unet').to(memory_format=torch.channels_last)
        self.vae=load(AutoencoderKL,'vae').to(memory_format=torch.channels_last)
        sch=DDIMScheduler.from_pretrained(str(path/'scheduler'),local_files_only=True)
        sch.set_timesteps(8)
        assert sch.timesteps.tolist()==profile['timesteps']
        self.ts=sch.timesteps.cuda()
        alpha=sch.alphas_cumprod[sch.timesteps].cuda()
        self.a=alpha.sqrt()
        self.b=(1-alpha).sqrt()
        self.next_a=torch.cat([self.a,sch.final_alpha_cumprod.cuda().sqrt().view(1)])
        self.next_b=torch.cat([self.b,(1-sch.final_alpha_cumprod.cuda()).sqrt().view(1)])
        self.graph={}
        for n in range(1,5):
            x=torch.zeros((2*n,4,64,64),device='cuda',dtype=torch.float16).to(memory_format=torch.channels_last)
            t=self.ts[:1].repeat(2*n)
            h=self.bank[:1].repeat(2*n,1,1)
            def call():
                return self.net(x,t,encoder_hidden_states=h,return_dict=False)[0]
            for _ in range(3): call()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): y=call()
            self.graph[n]=g,x,t,h,y
        self.z=x[:1].clone()
        def decode():
            return self.vae.decode(self.z/self.vae.config.scaling_factor,return_dict=False)[0]
        for _ in range(3): decode()
        self.decoder=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.decoder): self.image=decode()
        sync()
    def prepare(self,ids,z,depth):
        n=len(ids)
        g,x,t,h,y=self.graph[n]
        lat=torch.stack([z[i] for i in ids]).clone()
        steps=[depth[i] for i in ids]
        x.copy_(lat.repeat(2,1,1,1))
        t.copy_(torch.stack([self.ts[k] for k in steps]*2))
        h.copy_(torch.stack([self.bank[-1]]*n+[self.bank[i] for i in ids]))
        return g,lat,y,steps
    def advance(self,g,lat,y,steps):
        g.replay()
        neg,pos=y.chunk(2)
        eps=neg+7.5*(pos-neg)
        def coeff(v):
            return torch.stack([v[k] for k in steps]).view(-1,1,1,1)
        pred=(lat.float()-coeff(self.b)*eps)/coeff(self.a)
        return (coeff(self.next_a)*pred+coeff(self.next_b)*eps).half(),pred.half()
    def decode(self,x):
        self.z.copy_(x.unsqueeze(0))
        self.decoder.replay()
        return bool(self.image.isfinite().all().item())

def forecast(prefix):
    # acquire a serialized queue descriptor and score before starting any branch
    queued,rate=struct.unpack('!II',bytes(prefix))
    return 1/(1+math.exp((queued/rate-8)*1.7346010554))
def dispatch(elapsed,packet,pattern,depth,N,limit,service,tail):
    if max(depth)>0 and elapsed+service+tail>limit: return []
    if packet is not None: return [packet] if depth[packet]<N else []
    b=pattern if max(depth)<3 else 1
    return sorted([i for i,k in enumerate(depth) if k<N],key=lambda i:(depth[i],i))[:b]
def episode(model,name,s,j,pat,limit,arr,unit,tail):
    sd=name=='sd'
    repair=pat==5
    b=3 if repair else pat
    idx=(s*200+j)%150
    candidates=[(idx+37*i)%150 for i in range(4)]
    # Synthetic prefix-first channel. No access to future packet in predictor.
    rate=rand.randrange(500,1500)
    prefix=bytearray(struct.pack('!II',rand.choice([7,9])*rate,rate))
    regime=int(rand.random()> (0.85 if struct.unpack('!II',prefix)[0]==7*rate else 0.15))
    ti=2*regime+rand.randrange(2)
    T=arr[ti]
    action=rand.randrange(4)
    sync()
    start=clock()
    prediction=forecast(prefix)
    acquired=clock()
    depth=[0]*4
    if sd:
        noise=torch.randn((4,64,64),device='cuda',dtype=torch.float16,generator=torch.Generator(device='cuda').manual_seed(seed(idx%48)))
        z=[noise.clone() for _ in depth]
        preview=z.copy()
    else:
        z=[model.inputs[i].clone() for i in candidates]
    sync()
    ready=clock()
    ops=[]
    repaired=0
    selected=None
    while True:
        now=clock()
        packet=action if now-start>=T else None
        ids=dispatch(now-start,packet,b,depth,model.N,limit,unit,tail)
        decision=clock()
        if not ids: break
        if repair and packet is not None and not repaired and max(depth)>0:
            src=max((i for i in range(4) if i!=packet),key=depth.__getitem__)
            k=max(0,min(depth[src]-1,model.N-1))
            if sd:
                z[packet]=(model.a[k]*preview[src].float()+model.b[k]*noise).half()
                depth[packet]=k
            else: # exact rollback to the selected instance's immutable input
                z[packet]=model.inputs[candidates[packet]].clone()
                depth[packet]=0
            sync()
            repaired=clock()-decision
        if sd: args=model.prepare(ids,z,depth)
        else:
            k=depth[ids[0]]
            if not model.shuf:
                ids=[i for i in ids if depth[i]==k]
            state=torch.stack([z[i] for i in ids]).clone()
            ins=torch.stack([model.program[candidates[i],max(0,depth[i]-int(not model.shuf))] for i in ids])
        sync()
        cloned=clock()
        if sd:
            result,pred=model.advance(*args)
            for i,x in zip(ids,pred): preview[i]=x
        else: result=model.step(state,ins,k)
        for i,x in zip(ids,result):
            z[i]=x
            depth[i]+=1
        sync()
        done=clock()
        ops.append([ids,decision-now,cloned-decision,done-cloned,done-start,packet])
    # A packet can also arrive during stopping. Never use the true index early.
    if clock()-start>=T: selected=action
    pick=selected if selected is not None else depth.index(max(depth))
    before=clock()
    if sd:
        valid=model.decode(preview[pick])
        assert valid
    else: valid=model.verify(z[pick],candidates[pick],depth[pick])[0]
    sync()
    end=clock()
    duration=end-start
    return dict(task=name,session=s,episode=j,pattern=pat,instance=idx%48 if sd else idx,
        arrival=ti,action=action,selected=selected,prefix_bytes=struct.unpack('!II',prefix)[0],rate=rate,predict=prediction,
        forecast_ns=acquired-start,setup_ns=ready-acquired,steps=json.dumps(ops,separators=(',',':')),
        repair_ns=repaired,stop_ns=decision-now,decode_ns=end-before,duration_ns=duration,
        deadline_ns=limit,miss=int(duration>limit),depth=depth[pick],verified=int(valid and selected is not None))
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='1'
    assert not Path('gpu_start.json').exists(), 'no automatic GPU reruns'
    gpu=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=name,memory.free,uuid','--format=csv,noheader,nounits'],text=True).strip()
    assert 'A800' in gpu and int(gpu.split(',')[1])>=30720
    begin=clock()
    dump('gpu_start',dict(gpu=gpu,time=time.time(),torch=torch.__version__,diffusers=diffusers.__version__,transformers=transformers.__version__))
    signal.alarm(577)
    assert torch.cuda.device_count()==1
    torch.manual_seed(seed(0))
    models={'sd':Renderer(),'shuffle':Machine(0),'arith':Machine(1)}
    with open('verified_prefixes.csv','w') as out:
        w=csv.writer(out)
        w.writerow(['id','index','k','full','query','decoded'])
        for m in list(models.values())[1:]:
            curves=m.curves()
            w.writerows(curves)
            assert sum(r[3] for r in curves if r[2]==m.N)==150
    med=statistics.median
    params={}
    for name,m in models.items():
        warm=[episode(m,name,0,i,1,10**10,[0]*4,0,0) for i in range(8 if name=='sd' else 60)]
        setup=med([r['setup_ns'] for r in warm])
        service=med([sum(op[1:4]) for r in warm for op in json.loads(r['steps'])])
        tail=med([r['decode_ns'] for r in warm])
        params[name]=[cfg['sd_ms']*1e6 if name=='sd' else setup+12*service+tail,
            [v*1e6 for v in cfg['arrival_ms']] if name=='sd' else [setup+n*service for n in (6,7,9,10)],service,tail]
    dump('deadlines',params)
    print('calibrated',params,(clock()-begin)/1e9,flush=True)
    with open('live_timing_episodes.csv','x') as out:
        w=None
        for s in range(5):
            if s:
                torch.cuda.empty_cache()
                time.sleep(1.2)
            order={n:rand.sample([2,3,4,5]*50,200) for n in models}
            for j in range(200):
                if (clock()-begin)>565e9: raise TimeoutError
                for name in rand.sample(list(models),3):
                    row=episode(models[name],name,s,j,order[name][j],*params[name])
                    if not w:
                        w=csv.DictWriter(out,fieldnames=list(row))
                        w.writeheader()
                    w.writerow(row)
                if j%25==24:
                    out.flush()
                    print(s,j,(clock()-begin)*1e-9,flush=True)
    sync()
    dump('gpu_end',dict(seconds=(clock()-begin)/1e9,time=time.time(),peak=torch.cuda.max_memory_allocated()))
    signal.alarm(0)
if __name__=='__main__':
    with torch.inference_mode(): main()
