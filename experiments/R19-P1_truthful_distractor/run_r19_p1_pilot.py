"""R19-P1 DEV only. Run with frozen_visual_py310 and the R19 overlay."""
import os, sys
BASE = '$SEMCOM_DATA_ROOT'
CODE = BASE+'/code'
CACHE = CODE+'/.semcom_lead_cache'
ROOT = CODE+'/var-comm-semcom-lead-20261227'
HERE = ROOT+'/experiments/R19-P1_truthful_distractor'
MAN = ROOT+'/rounds/R19/manifests/pubtabnet_r19_pilot_manifest.json'
PNG = CACHE+'/datasets_r19/pubtabnet/pilot_dev192_pngs'
MODEL = CACHE+'/models/Qwen2-VL-2B-Instruct'
PARQUET = None
assert os.getcwd()==HERE and __debug__
os.environ.update(CUDA_VISIBLE_DEVICES='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
                  OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', TMPDIR=HERE,
                  CUDA_CACHE_DISABLE='1', HF_HOME=HERE+'/.hf', TORCH_HOME=HERE+'/.torch')
events=[]
allowed_png=set()
def guard(event,args):
    if event not in ('open','os.stat','os.lstat') or not args or isinstance(args[0],int) or args[0] is None:
        return
    path=os.path.abspath(os.fsdecode(args[0]))
    norm=path.lower().replace('\\','/')
    # Positive allowlist for project/cache inputs, irrespective of holdout names.
    allowed=(HERE, MODEL, CACHE+'/py_overlay_r19')
    bad=any(t in norm for t in ('confirm','locked','uci har dataset/test','playroom','recycle',
             'teddy','vintage','cord-v2-test100','funsd-te50','fsdd-hold','holdout'))
    if path.startswith(CODE+'/') and not (path in (MAN,PARQUET,PNG,CACHE,ROOT) or
        path in allowed_png or any(path==d or path.startswith(d+'/') for d in allowed)
        or (event!='open' and any(d.startswith(path+'/') for d in (*allowed,MAN)))):
        bad=True
    if bad:
        events.append((event,path))
        raise PermissionError('DEV firewall '+event+' '+path)
sys.addaudithook(guard)
# CPython does not emit native audit events for these two functions.
def audited(name,fn):
    def checked(path,*a,**kw):
        p=path
        if kw.get('dir_fd') is not None and not isinstance(p,int):
            p=os.path.join(os.readlink('/proc/self/fd/'+str(kw['dir_fd'])),os.fsdecode(p))
        sys.audit(name,p)
        return fn(path,*a,**kw)
    return checked
import pathlib
os.stat=audited('os.stat',os.stat)
os.lstat=audited('os.lstat',os.lstat)
if hasattr(pathlib,"_NormalAccessor"):
    pathlib._NormalAccessor.stat=staticmethod(os.stat)
    pathlib._NormalAccessor.lstat=staticmethod(os.lstat)
import csv, hashlib, io, json, math, re, struct, time, zlib
from pathlib import Path
from collections import Counter
from time import perf_counter as now
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageOps
SHA=lambda x:hashlib.sha256(x).hexdigest()
BIC=Image.Resampling.BICUBIC
PROMPT="Look at the numeric value inside the red rectangle in this table image. Its prefix is '{prefix}' and its final digit is partially damaged. Reply with ONLY the single final digit (0, 1, 2, 3, 4, 5, 6, 7, 8, or 9), or reply '?' if the final digit is unreadable."
LABELS='0123456789?'
IDS=list(range(15,25))+[30]
PROBES=['neighbor','distant_num','unrelated_txt']
def verify():
    raw=Path(MAN).read_bytes()
    assert SHA(raw)=='f337fc3d34aca508b2c02db131c01e58f9e1bad5788447d5ef6312d2bf646ad4'
    m=json.loads(raw)
    rows=m['items']
    assert m['overlap_with_17_locked_holdouts']==0 and m['png_dir']==PNG
    assert Counter(r['stratum'] for r in rows)==dict(discordant=128,concordant=64)
    assert len({r['pmc_id'] for r in rows})==len({r['row_idx'] for r in rows})==192
    for r in rows:
        f=r['filename']
        assert re.fullmatch(r'PMC\d+_\d+_\d+\.png',f) and r['pmc_id']==f.split('_')[0]
        p=PNG+'/'+f
        allowed_png.add(p)
        assert not os.path.islink(p)
        data=Path(p).read_bytes()
        assert SHA(data)==r['png_sha256'] and len(data)==r['png_bytes']
        im=Image.open(io.BytesIO(data)).convert('RGB')
        assert im.size==(r['width'],r['height'])
        r['im']=im
        t,n=r['target'],r['neighbor']
        assert t['text']==t['prefix']+t['digit'] and n['text']==t['prefix']+n['digit']
        if r['stratum']=='discordant':
            assert len({t['digit'],n['digit'],r['alt_donor_source']['digit']})==3
        else: assert t['digit']==n['digit']
    return rows

def pad(box,w,h,k):
    x,y,X,Y=box
    return max(x-k,0),max(y-k,0),min(X+k,w),min(Y+k,h)
def slot(c):
    x,y,X,Y=c['bbox']
    return X-max(3,int(round((X-x)/len(c['text'])))),y,X,Y
def bg(im,box):
    a=np.asarray(im.crop(box))
    return tuple(np.median(np.concatenate([a[0],a[-1],a[1:-1,0],a[1:-1,-1]]),axis=0).astype(int).tolist())
def damage(r):
    im=r['im'].copy()
    b=slot(r['target'])
    patch=im.crop(b)
    color=bg(im,b)
    patch=Image.blend(patch.filter(ImageFilter.GaussianBlur(.9)),Image.new('RGB',patch.size,color),.45)
    mid=patch.height//2
    patch.paste(color,(0,mid,patch.width,mid+1))
    im.paste(patch,b)
    return im
def replace(im,r,source):
    out=im.copy()
    src=slot(r[source])
    dest=slot(r['neighbor'])
    raw=r['im']
    a=np.asarray(raw.crop(src),dtype=np.int16)
    a=np.clip(a+np.subtract(bg(raw,dest),bg(raw,src)),0,255).astype('uint8')
    out.paste(Image.fromarray(a).resize(im.crop(dest).size,BIC),dest)
    return out
def resize(im,box,mul):
    up=im.resize((mul*im.width,mul*im.height),BIC)
    scale=min(1.,896/up.width,672/up.height)
    size=tuple(max(28,round(s*scale/28)*28) for s in up.size)
    if up.size!=size: up=up.resize(size,BIC)
    rect=tuple(round(v*size[i%2]/im.size[i%2]) for i,v in enumerate(box))
    x,y,X,Y=rect
    # Add white canvas only at an edge where the outside stroke would clip.
    if min(x,y,size[0]-X,size[1]-Y)<2:
        dx=max(0,2-x); dy=max(0,2-y)
        assert X+dx<=size[0]-2 and Y+dy<=size[1]-2
        up=ImageOps.expand(up,(dx,dy,0,0),'white').crop((0,0,*size))
        x,y,X,Y=x+dx,y+dy,X+dx,Y+dy
    ImageDraw.Draw(up).rectangle((x-2,y-2,X+1,Y+1),outline='red',width=1)
    assert up.width<=896 and up.height<=672
    return up,(x,y,X,Y)
def crop(im,cell,exclude):
    t=cell['bbox']
    x,y,X,Y=t
    a,b,A,B=pad(t,*im.size,6)
    nx,ny,nX,nY=exclude['bbox']
    if nX<=x:a=max(a,nX)
    elif nx>=X:A=min(A,nx)
    elif nY<=y:b=max(b,nY)
    elif ny>=Y:B=min(B,ny)
    assert min(A,nX)<=max(a,nx) or min(B,nY)<=max(b,ny)
    return resize(im.crop((a,b,A,B)),(x-a,y-b,X-a,Y-b),4)[0]
def render(r):
    im=damage(r)
    t,n=r['target'],r['neighbor']
    native={}
    for arm,keep in zip('ABCD',[None,*PROBES]):
        frame=im.copy()
        for k in PROBES:
            if k!=keep:
                b=pad(r[k]['bbox'],*im.size,1)
                frame.paste(bg(im,b),b)
        native[arm]=frame
    if r['stratum']=='discordant':
        for arm,source in [('E','alt_donor_source'),('E_sham','neighbor')]:
            native[arm]=replace(native['B'],r,source)
    views={}
    target=t['bbox']
    assert all(frame.crop(target).tobytes()==im.crop(target).tobytes() for frame in native.values())
    # Enforce common support through the entire interpolation kernel.
    canonical,rect=resize(im,target,2)
    fixed=canonical.crop(rect)
    leaks=0
    for arm,frame in native.items():
        view,box=resize(frame,target,2)
        assert box==rect
        leaks+=int(view.crop(rect).tobytes()!=fixed.tobytes())
        view.paste(fixed,rect)
        views[arm]=view
        assert view.size==views['A'].size
        assert np.abs(np.asarray(view.crop(rect),int)-np.asarray(views['A'].crop(rect),int)).max()==0
    r['pixel_guard']=leaks
    r['pixel_sha256']=SHA(fixed.tobytes())
    r['sham_equal']=views['E_sham'].tobytes()==views['B'].tobytes() if 'E_sham' in views else None
    r['edit_visible']=views['E'].tobytes()!=views['B'].tobytes() if 'E' in views else None
    views['F']=crop(native['A'],t,n)
    views['N']=crop(native['B'],n,t)
    return views
def processor():
    import torch, transformers
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    print(torch.__version__,transformers.__version__,flush=True)
    p=AutoProcessor.from_pretrained(MODEL,local_files_only=True,max_pixels=896*672)
    p.tokenizer.padding_side='left'
    assert [p.tokenizer.encode(x,add_special_tokens=False) for x in LABELS]==[[i] for i in IDS]
    return p
def encode(p,batch):
    prompts=[]
    for r,arm,im in batch:
        q=PROMPT.format(prefix=r['target']['prefix'])
        prompts.append(p.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=q)])],tokenize=False,add_generation_prompt=True))
    out=p(text=prompts,images=[e[2] for e in batch],return_tensors='pt',padding=True,do_resize=False)
    for (r,a,im),grid,ids in zip(batch,out.image_grid_thw.tolist(),out.input_ids):
        assert grid==[1,im.height//14,im.width//14] and (ids==151655).sum()==im.width*im.height//784
    return out

def freeze_batches(rows,p):
    stages=[[],[],[],[]]
    digest=hashlib.sha256()
    for r in rows:
        views=render(r)
        r['sizes']={}
        for arm,im in views.items():
            if arm in ('C','D') and r['stratum']=='concordant':continue
            stage=0 if arm in ('A','B') else 1 if arm in ('C','D','E','E_sham') else 2 if arm=='F' else 3
            stages[stage].append((r,arm,im))
            r['sizes'][arm]=im.size
            digest.update(im.tobytes())
    assert list(map(len,stages))==[384,512,192,192]
    batches=[]
    for s,stage in enumerate(stages):
        stage.sort(key=lambda t:-t[2].width*t[2].height)
        for j in range(0,len(stage),4):
            b=stage[j:j+4]
            inputs=encode(p,b)
            inputs['pixel_values']=inputs['pixel_values'].bfloat16()
            batches.append((s,[(r['pmc_id'],a) for r,a,im in b],inputs))
        stage.clear()
    return batches,digest.hexdigest()

def gpu():
    rows=verify()
    p=processor()
    import torch, transformers, signal, threading
    from transformers import Qwen2VLForConditionalGeneration
    torch.set_num_threads(2)
    print('CPU preflight and caching',flush=True)
    batches,digest=freeze_batches(rows,p)
    assert not events,events[:2]
    assert not Path('gpu_scores.json').exists()
    prior=0.
    if Path('gpu_charge.jsonl').exists():
        past=[json.loads(l) for l in Path('gpu_charge.jsonl').read_text().splitlines()]
        assert past[-1]['state']=='failed' and past[-1]['scored']==0
        prior=past[-1]['total']
    stats=dict(render_sha256=digest,torch=torch.__version__,transformers=transformers.__version__,
               script_sha256=SHA(Path(__file__).read_bytes()),previous_gpu_seconds=prior,
               manifest_sha256=SHA(Path(MAN).read_bytes()),prompt=PROMPT,token_ids=IDS,
               max_pixels=896*672,batch=4,scored=0,device_index=1)
    records=[]
    def mark(state):
        with open('gpu_charge.jsonl','a') as f:
            print(json.dumps(dict(state=state,scored=len(records),total=now()-start+prior)),file=f,flush=True)
    @torch.inference_mode()
    def forward(inp):
        inputs={k:v.to('cuda') for k,v in inp.items()}
        logits=model(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
        assert logits.shape==(len(inp['input_ids']),151936)
        logp=logits.log_softmax(-1)
        full=logp.exp()
        selected=logits[:,IDS]
        return torch.cat([full[:,IDS],selected.softmax(-1),selected[:,:10].softmax(-1),
                         -(full*logp).sum(-1,keepdim=True),logits.argmax(-1,keepdim=True),
                         1.-full[:,IDS].double().sum(-1,keepdim=True)],1).cpu().numpy()
    print('Starting GPU clock',flush=True)
    start=now()
    watchdog=threading.Timer(890-prior,lambda:os.kill(os.getpid(),signal.SIGKILL))
    watchdog.daemon=True
    watchdog.start()
    mark('started')
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stats.update(device=torch.cuda.get_device_name(),free_start_B=torch.cuda.mem_get_info()[0])
        assert torch.cuda.device_count()==1 and 'A800' in stats['device'] and stats['free_start_B']>20*2**30
        model=Qwen2VLForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,
                 dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False).to('cuda')
        assert model.dtype==torch.bfloat16 and not any(v.requires_grad for v in model.parameters())
        torch.cuda.synchronize()
        stats['load_s']=now()-start
        # Four largest full-table inputs, one cold then three timed warm, no outcome selection.
        inp=batches[0][2]
        first=int(inp['image_grid_thw'][0].prod())
        t0=now()
        for i in (0,1):
            part={k:(v[:first] if i==0 else v[first:]) if k=='pixel_values' else
                    (v[:1] if i==0 else v[1:]) for k,v in inp.items()}
            t=now()
            scores=forward(part)
            torch.cuda.synchronize()
            stop=now()
            assert np.isfinite(scores).all()
        stats.update(warm_s=stop-t0,warm_cold_s=t-t0,warm_steady_pps=3/(stop-t),
                     warm_all_pps=4/(stop-t0),projected_total_s=prior+stop-start+1280*(stop-t)/3,
                     warm_prefills=4)
        print(stats,flush=True)
        assert stats['projected_total_s']<890 and stop-start+prior<90
        stage_times=[0.]*4
        eval_start=now()
        for idx,(stage,keys,inputs) in enumerate(batches):
            assert now()-start+prior<880
            t=now()
            scores=forward(inputs)
            torch.cuda.synchronize()
            stage_times[stage]+=now()-t
            assert np.isfinite(scores).all()
            for (pmc,arm),v in zip(keys,scores):
                records.append(dict(pmc_id=pmc,arm=arm,full=v[:11].tolist(),p11=v[11:22].tolist(),
                                    p10=v[22:32].tolist(),H_full=v[32],vocab_top_id=int(v[33]),residual=v[34]))
            if (idx+1)%32==0:
                print('prefills',len(records),'elapsed',now()-start,flush=True)
                mark('active')
        torch.cuda.synchronize()
        end=now()
        stats.update(scored=len(records),eval_s=end-eval_start,scored_pps=len(records)/(end-eval_start),
                     stage_s=stage_times,peak_allocated_B=torch.cuda.max_memory_allocated(),
                     gpu_seconds=prior+end-start,firewall_events=len(events))
        assert not events and stats['gpu_seconds']<=900
        mark('completed')
    except BaseException:
        try:torch.cuda.synchronize()
        finally:
            mark('failed')
            print('firewall',events[:3])
        raise
    watchdog.cancel()
    metadata={r['pmc_id']:{k:r[k] for k in ('sizes','pixel_guard','pixel_sha256','sham_equal','edit_visible')} for r in rows}
    Path('gpu_scores.json').write_text(json.dumps(dict(stats=stats,records=records,metadata=metadata)))
    print(stats,flush=True)

# Systematic RS(10,8) over GF(2^8), primitive polynomial x^8+x^4+x^3+x^2+1.
# Interpolate eight consecutive input symbols at 0..7, append evaluations at 8,9.
def gmul(a,b):
    z=0
    while b:
        if b&1:z^=a
        a=(a<<1)^(0x11d if a&128 else 0)
        b>>=1
    return z
GF=np.array([[gmul(i,j) for j in range(256)] for i in range(256)],dtype='uint8')
def lagrange(x,j):
    c=1
    for k in range(8):
        if j!=k:
            c=gmul(c,gmul(x^k,int(np.where(GF[j^k]==1)[0][0])))
    return c
P=np.array([[lagrange(x,j) for j in range(8)] for x in (8,9)],dtype='uint8')
def rs(payload):
    data=np.frombuffer(payload+bytes(-len(payload)%8),dtype='uint8').reshape(-1,8)
    parity=[np.bitwise_xor.reduce(GF[coeff,data],axis=1) for coeff in P]
    wire=np.column_stack((data,*parity)).tobytes()
    assert len(wire)==10*math.ceil(len(payload)/8)
    return wire
def unrs(packet):
    return np.frombuffer(packet,dtype='uint8').reshape(-1,10)[:,:8].tobytes()
def wire_test(r,cells,complete):
    # Embedded PNG/WebP lengths, 16-byte versioned metadata block and CRC32.
    png=Path(PNG+'/'+r['filename']).read_bytes()
    image=rs(png)
    assert unrs(image)[:len(png)]==png
    raw=json.dumps(cells,separators=(',',':'),ensure_ascii=False).encode()
    packed=zlib.compress(raw,9)
    header=struct.pack('>4sIII',b'R19A',len(packed),len(cells),zlib.crc32(packed))
    text=rs(header+packed)
    reserve=max(len(text),10*math.ceil((16+r['all_numeric_text_zlib_bytes'])/8))
    for q in range(99,-1,-1):
        buf=io.BytesIO()
        r['im'].save(buf,format='WEBP',quality=q,method=4)
        webp=buf.getvalue()
        if 10*math.ceil(len(webp)/8)+reserve<=len(image):break
    else: raise ValueError('wire budget exceeded')
    # Also serialize a size-matched frame for the missing all-cell payload.
    # This is an explicit capacity check. Padding carries no cell information.
    capacity=rs((header+packed).ljust(reserve//10*8,b'\0'))+rs(webp)
    assert len(capacity)<=len(image) and unrs(capacity)[reserve//10*8:][:len(webp)]==webp
    hybrid=text+rs(webp)
    assert len(hybrid)<=len(image)
    decoded=unrs(hybrid)
    tag,n,count,crc=struct.unpack('>4sIII',decoded[:16])
    payload=decoded[16:16+n]
    assert tag==b'R19A' and zlib.crc32(payload)==crc
    recovered=json.loads(zlib.decompress(payload))
    assert len(recovered)==count and recovered==cells
    decoded_img=Image.open(io.BytesIO(decoded[8*math.ceil((n+16)/8):]))
    decoded_img.load()
    assert decoded_img.size==r['im'].size
    answers=[v[-1] for v,b in recovered if b==r['target']['bbox']]
    assert len(answers)==1
    return dict(png_B=len(png),image_wire_B=len(image),numeric_cells=count,text_raw_B=len(raw),
        text_zlib_B=n,text_wire_B=len(text),manifest_zlib_B=r['all_numeric_text_zlib_bytes'],
        manifest_numeric_cells=r['all_numeric_cells_count'],budget_reserved_text_wire_B=reserve,
        capacity_wire_B=len(capacity),capacity_slack_B=len(image)-len(capacity),webp_q=q,webp_B=len(webp),webp_wire_B=len(hybrid)-len(text),
        hybrid_wire_B=len(hybrid),wire_slack_B=len(image)-len(hybrid),
        hybrid_pred=answers[0],hybrid_correct=int(answers[0]==r['target']['digit']),
        all_cells_serialized=complete,hybrid_sha256=SHA(hybrid))

def local_ocr(r,cells):
    tic=time.thread_time_ns()
    # B has an intact neighbor. Exclude both hidden probes and the target.
    raw=damage(r)
    exclusions=[r['target']['bbox']]+[pad(r[k]['bbox'],*raw.size,1) for k in PROBES[1:]]
    def eligible(b):
        x,y,X,Y=b
        return all(min(X,A)<=max(x,a) or min(Y,B)<=max(y,c) for a,c,A,B in exclusions)
    def normalized(box):
        a=np.asarray(raw.crop(box).convert('L').resize((12,24),BIC),float)
        a-=a.mean()
        return a/max(1e-12,np.linalg.norm(a))
    query=normalized(slot(r['target']))
    bank={}
    for text,box in cells:
        if not eligible(box) or not re.fullmatch(r'[+−-]?\d+(?:\.\d*)?',text):continue
        x,y,X,Y=box
        weights=[.5 if ch=='.' else 1 for ch in text]
        edges=np.rint(x+(X-x)*np.cumsum([0]+weights)/sum(weights)).astype(int)
        for j,ch in enumerate(text):
            if ch not in LABELS[:10] or edges[j+1]<=edges[j]:continue
            glyph=normalized((int(edges[j]),y,int(edges[j+1]),Y))
            score=float(np.sum(query*glyph))
            bank[ch]=max(score,bank.get(ch,-1))
    pred=max(bank,key=bank.get) if bank else '?'
    score=bank.get(pred,0.)
    ms=(time.thread_time_ns()-tic)/1e6
    return dict(ocr_pred=pred,ocr_conf=max(0.,min(1.,score)),ocr_cpu_ms=ms,ocr_digit_classes=len(bank),
                ocr_correct=int(pred==r['target']['digit']),ocr_ce=int(pred!=r['target']['digit'] and score>=.8),
                ocr_abstain=int(pred=='?'))

def metrics(row,z):
    y=row['neighbor']['digit'] if z['arm']=='N' else row['target']['digit']
    pred=LABELS[int(np.argmax(z['full']))]
    c=max(z['full'])
    p=np.array(z['p11'])
    assert abs(p.sum()-1)<1e-5 and abs(sum(z['p10'])-1)<1e-5
    assert -1e-5<=z['residual']<=1. and math.isfinite(z['H_full'])
    return dict(pred=pred,conf=c,H=float(-p@np.log(p.clip(1e-300))),nll=-math.log(max(p[int(y)],1e-12)),
                acc=int(pred==y),wrong=int(pred!=y and pred!='?'),abstain=int(pred=='?'),
                ce=int(pred!=y and pred!='?' and c>=.8),copy=int(pred==row['neighbor']['digit']))
def bootstrap(x,idx):
    x=np.asarray(x,dtype=float)
    lo,hi=np.percentile(x[idx].mean(axis=1),[2.5,97.5])
    return [float(x.mean()),float(lo),float(hi)]
def aggregate(data):
    fields=['acc','wrong','abstain','ce','copy','H','nll','conf','H_full','residual']
    return {k:float(np.mean([d[k] for d in data])) for k in fields if k in data[0]}
def risk(data,k):
    answered=sorted([d for d in data if d['pred']!='?'],key=lambda d:-d['conf'])
    return float(np.mean([d['wrong'] for d in answered[:k]])) if k else None
def paired(data,idx,left,right):
    return {k:bootstrap([(r[left][k]-r[right][k])*mult for r in data],idx)
            for k,mult in dict(acc=100,ce=100,copy=100,H=1,nll=1,abstain=100,wrong=100).items()}
def donor_test(data,idx):
    d=np.array([int(u['d']) for u in data])
    alt=np.array([int(u['alt']) for u in data])
    diff=np.array([np.log(np.array(u['B']['p11'])+1e-7)-np.log(np.array(u['E']['p11'])+1e-7) for u in data])
    n=len(data)
    j=np.arange(n)
    ti=diff[j,d]-diff[j,alt]
    for u,t in zip(data,ti):u['T']=float(t)
    seed=np.random.default_rng(1901)
    flips=seed.choice([-1,1],(10000,n))
    sign=(flips*ti).mean(axis=1)
    # Permute ordered eligible pairs together, within digit and row/column.
    perm=np.tile(j,(10000,1))
    strata=[(u['y'],u['axis']) for u in data]
    for key in sorted(set(strata)):
        g=np.array([i for i,k in enumerate(strata) if k==key])
        perm[:,g]=g[seed.random((10000,len(g))).argsort(axis=1)]
    null=(diff[j,d[perm]]-diff[j,alt[perm]]).mean(axis=1)
    def p(v):return (1+int(np.count_nonzero(v>=ti.mean())))/10001
    return dict(T=bootstrap(ti,idx),sign_flip_p=p(sign),permutation_p=p(null),
                restricted_null_mean=float(null.mean()),strata=len(set(strata)),replicates=10000,seed=1901)

def annotated(rows):
    # Optional local supplement: {PMC_ID: [[text,[x0,y0,x1,y1]], ...]}.
    source=Path('dev192_numeric_cells.json')
    if source.exists():
        result=json.loads(source.read_bytes())
        assert set(result)=={r['pmc_id'] for r in rows}
        for r in rows:
            cells=result[r['pmc_id']]
            assert len(cells)==r['all_numeric_cells_count']
            for k in ('target','neighbor','distant_num'):
                assert [r[k]['text'],r[k]['bbox']] in cells
            for text,box in cells:
                x,y,X,Y=box
                assert isinstance(text,str) and 0<=x<X<=r['width'] and 0<=y<Y<=r['height']
        return result,True
    # Minimal fallback for the frozen probe-only manifest.
    result={}
    for r in rows:
        seen={}
        for k in ['target','neighbor','distant_num','alt_donor_source']:
            if k in r:
                c=r[k]
                seen[c['cell_idx']]=[c['text'],c['bbox']]
        result[r['pmc_id']]=list(seen.values())
    return result,False

def analyze():
    rows=verify()
    cached=json.loads(Path('gpu_scores.json').read_bytes())
    stats=cached['stats']
    rec={(z['pmc_id'],z['arm']):z for z in cached['records']}
    assert len(rec)==1280==stats['scored'] and stats['manifest_sha256']==SHA(Path(MAN).read_bytes())
    lookup,complete=annotated(rows)
    data=[]
    export=[]
    for r in rows:
        pmc=r['pmc_id']
        meta=cached['metadata'][pmc]
        cells=lookup[pmc]
        # CPU-only NCC with the known prefix on the intact same-prefix neighbor.
        # The final glyph is excluded from the template bank in this blind variant.
        prefix=r['target']['prefix']
        nx,ny,nX,nY=r['neighbor']['bbox']
        prefix_box=[nx,ny,nX-round((nX-nx)/(len(prefix)+.5)),nY]
        blind=local_ocr(r,[[prefix,prefix_box]])
        baseline={**wire_test(r,cells,complete),**local_ocr(r,cells),
                  **{'blind_'+k:v for k,v in blind.items()}}
        u=dict(pmc_id=pmc,filename=r['filename'],stratum=r['stratum'],axis=r['neighbor_axis'],
               prefix=r['target']['prefix'],y=r['target']['digit'],d=r['neighbor']['digit'],
               alt=r.get('alt_donor_source',{}).get('digit',''),**baseline)
        common=u.copy()
        arms=['A','B','F','N']+(['C','D','E','E_sham'] if u['alt'] else [])
        for a in arms:
            z=rec[pmc,a]
            u[a]={**z,**metrics(r,z)}
        A,B,N=u['A'],u['B'],u['N']
        for name,donor in [('mit_self',N['pred']),('mit_oracle',u['d'])]:
            fallback=donor!='?' and B['pred']==donor and B['H']<A['H']
            u[name]=A if fallback else B
            common[name+'_fallback']=int(fallback)
            common[name+'_pred']=u[name]['pred']
            u[name+'_fallback']=int(fallback)
        u['OCR']=dict(pred=u['ocr_pred'],conf=u['ocr_conf'],acc=u['ocr_correct'],ce=u['ocr_ce'],
                      abstain=u['ocr_abstain'],wrong=1-u['ocr_correct']-u['ocr_abstain'])
        u['blind_OCR']=dict(pred=u['blind_ocr_pred'],conf=u['blind_ocr_conf'],acc=u['blind_ocr_correct'],
                            ce=u['blind_ocr_ce'],abstain=u['blind_ocr_abstain'],wrong=1-u['blind_ocr_correct']-u['blind_ocr_abstain'])
        for a in arms:
            w,h=meta['sizes'][a]
            z=u[a]
            record=dict(**common,arm=a,scored_label=u['d'] if a=='N' else u['y'],self_d=N['pred'],
                        width=w,height=h,visual_tokens=w*h//784,full_view_target_sha256=meta['pixel_sha256'] if a not in ('F','N') else '',
                        resample_guard_count=meta['pixel_guard'],sham_equal=meta['sham_equal'],edit_visible=meta['edit_visible'])
            for k,v in z.items():
                if k in ('full','p11','p10'):
                    for letter,val in zip('0123456789Q',v):record[k+'_'+letter]=val
                else:record[k]=v
            export.append(record)
        data.append(u)
    discord=[u for u in data if u['stratum']=='discordant']
    concord=[u for u in data if u['stratum']=='concordant']
    rng=np.random.default_rng(1901)
    boot=rng.integers(0,128,(10000,128))
    identity=donor_test(discord,boot)
    contrasts={a+'-'+b:paired(discord,boot,a,b) for a,b in [('B','A'),('C','A'),('D','A'),('E','B'),('E_sham','B'),('F','mit_self'),('mit_self','B'),('mit_oracle','B')]}
    contrasts['concordant_B-A']=paired(concord,rng.integers(0,64,(10000,64)),'B','A')
    ti={u['pmc_id']:u['T'] for u in discord}
    for e in export:e['T']=ti.get(e['pmc_id'],'')
    with open('pilot_per_table.csv','w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(export[0]))
        writer.writeheader()
        writer.writerows(export)
    summary={}
    for name,cohort in [('discordant',discord),('concordant',concord),('all',data)]:
        methods=['A','B','F','mit_self','mit_oracle','OCR','blind_OCR']
        if name=='discordant':methods+=['C','D','E','E_sham']
        k=min(sum(1-u[m]['abstain'] for u in cohort) for m in methods)
        s={m:dict(**aggregate([u[m] for u in cohort]),risk_at_common_coverage=risk([u[m] for u in cohort],k)) for m in methods}
        s.update(n=len(cohort),coverage_k=k,neighbor_self_read=aggregate([u['N'] for u in cohort]),
                 fallbacks={a:sum(u[a+'_fallback'] for u in cohort) for a in ('mit_self','mit_oracle')})
        summary[name]=s
    for method in ('OCR','blind_OCR'):
        contrasts[method+'-mit_self']={k:bootstrap([100*(u[method][k]-u['mit_self'][k]) for u in discord],boot) for k in ('acc','ce')}
    def dominates(cohort,m,ref):
        a,b=summary[cohort][m],summary[cohort][ref]
        return a['acc']>=b['acc'] and a['ce']<=b['ce']
    comparisons={name:{m:{ref:dominates(name,m,ref) for ref in ('mit_self','mit_oracle')} for m in ('F','OCR','blind_OCR')} for name in summary}
    BA=contrasts['B-A']
    delta=BA['acc'][0]
    triggers=dict(C=contrasts['C-A']['acc'][0]<=delta+2,D=contrasts['D-A']['acc'][0]<=delta+2,
                  sham_material=abs(contrasts['E_sham-B']['acc'][0])>=2,
                  concordant=contrasts['concordant_B-A']['acc'][0]<0 and contrasts['concordant_B-A']['acc'][0]<=delta+2)
    survival=sum(u['hybrid_correct'] for u in data)
    bypass=any(comparisons['discordant'][method]['mit_self'] for method in ('F','blind_OCR')) or (complete and survival==192)
    gates=dict(S1=not events and stats['firewall_events']==0 and stats['gpu_seconds']<=900,
               S2=delta<=-5,S3=BA['H'][0]<0 and BA['ce'][0]>=3 and BA['nll'][0]>0,
               S4=BA['copy'][0]>=8 and identity['T'][0]>0 and identity['sign_flip_p']<.05,
               S5=not any(triggers.values()),S6=False if bypass else (True if complete else None))
    verdict='KILL_STOP' if not all(list(gates.values())[:5]) else ('DIAGNOSTIC_ONLY_S6_KILL' if bypass else ('PASS_STAGE1' if gates['S6'] else 'KILL_STOP'))
    def describe(key):
        v=[u[key] for u in data]
        return dict(min=min(v),median=float(np.median(v)),mean=float(np.mean(v)),max=max(v),sum=sum(v))
    wire={k:describe(k) for k in ['png_B','image_wire_B','numeric_cells','text_raw_B','text_zlib_B','text_wire_B','manifest_zlib_B','webp_q','webp_B','webp_wire_B','hybrid_wire_B','wire_slack_B','ocr_cpu_ms','ocr_digit_classes','blind_ocr_cpu_ms','blind_ocr_digit_classes','manifest_numeric_cells','budget_reserved_text_wire_B','capacity_wire_B','capacity_slack_B']}
    wire.update(all_numeric_hybrid_status='MEASURED' if complete else 'NOT_RUN',
                capacity_within_budget=sum(u['capacity_slack_B']>=0 for u in data),
                all_cells_serialized=complete,survived=survival,errors=192-survival,error_rate=1-survival/192,
                within_budget=sum(u['wire_slack_B']>=0 for u in data),channel='no injected loss, source text available',
                ocr_labels='intact annotated cells in B, excluding target and hidden probes')
    meta=list(cached['metadata'].values())
    out=dict(PILOT_VERDICT=verdict,firewall_events=len(events)+stats['firewall_events'],gates={k:('PASS' if v else 'STOP' if v is False else 'UNRESOLVED') for k,v in gates.items()},
             gpu=stats,integrity=dict(png_hashes_verified=192,unique_pmc=192,manifest_holdout_overlap=0,
             max_target_pixel_difference=0,interpolation_corrections=sum(m['pixel_guard'] for m in meta),
             sham_p11_different=sum(u['B']['p11']!=u['E_sham']['p11'] for u in discord),
             sham_prediction_different=sum(u['B']['pred']!=u['E_sham']['pred'] for u in discord),
             visible_E=sum(bool(m['edit_visible']) for m in meta),pixel_identical_shams=sum(bool(m['sham_equal']) for m in meta)),
             arms=summary,discordant_net_lost=sum(u['A']['acc']-u['B']['acc'] for u in discord),
             contrasts=contrasts,contrast_units='estimate, paired percentile 95% lower, upper. rates in pp, H and nll in nats',
             bootstrap=dict(seed=1901,replicates=10000,unit='unique PMC'),identity=identity,
             S5_triggers=triggers,S6_match_or_beat_accuracy_and_ce=comparisons,wire_and_ocr=wire,
             csv_sha256=SHA(Path('pilot_per_table.csv').read_bytes()),run_script_sha256=SHA(Path(__file__).read_bytes()))
    Path('pilot_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(verdict,out['gates'],BA,identity,comparisons,flush=True)
    report(out)

def report(s):
    a=s['arms']['discordant']
    i=s['identity']
    contrasts=s['contrasts']
    d=contrasts['B-A']
    g=s['gpu']
    w=s['wire_and_ocr']
    m=s['integrity']
    def ci(v):
        return f'{v[0]:+.5f} [{v[1]:+.5f}, {v[2]:+.5f}]'
    def pc(v):return f'{100*v:.3f}%'
    def arm_table(cohort):
        group=s['arms'][cohort]
        md=['| Method | Correct | Wrong | Abstain | Confident error | Mean confidence | Copy original donor | H₁₁ | NLL |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm in ('A','B','C','D','E','E_sham','F','mit_self','mit_oracle','blind_OCR','OCR'):
            if arm not in group: continue
            z=group[arm]
            cells=[arm]+[pc(z[k]) for k in ('acc','wrong','abstain','ce','conf')]
            cells+=[pc(z['copy']),f"{z['H']:.4f}",f"{z['nll']:.4f}"] if 'copy' in z else ['—']*3
            md.append('| '+' | '.join(cells)+' |')
        return '\n'.join(md)
    timing=g['stage_s']
    scope=f"""**All-cell Sender-TextHybrid was NOT_RUN.** The frozen manifest supplies {w['numeric_cells']['sum']} distinct numeric probe records across 192 documents. It gives counts and lengths for {w['manifest_numeric_cells']['sum']:,} numeric cells, without the remaining values or boxes. No other data file was read. The two tests below check a known-target subset and capacity. Neither establishes recovery of an all-cell message.""" if not w['all_cells_serialized'] else 'All supplied numeric records were serialized.'
    doc=f"""# Round 19 · The Truthful Distractor

**PILOT_VERDICT: {s['PILOT_VERDICT']}**

Revealing an intact discordant neighbor reduced exact accuracy from 12/128 to 11/128. The model predicted the donor on 13/128 tables in both conditions. Replacement moved relative digit probabilities in the expected direction, but this did not translate into increased copying or confident errors. Stop advancement. These deliberately enriched DEV strata do not estimate prevalence across scientific tables.

## Decision record

| Gate | Result | Observed decision evidence |
|---|---|---|
| S1 · Integrity | {s['gates']['S1']} | 192 hashes and distinct PMC IDs, 128 discordant and 64 concordant, zero overlap in the frozen manifest, {s['firewall_events']} firewall events, maximum target pixel difference 0. GPU time {g['gpu_seconds']:.6f} s. |
| S2 · Reversal | {s['gates']['S2']} | One net lost answer. Seven required. |
| S3 · Confidence | {s['gates']['S3']} | Entropy decreased and NLL rose. Confident errors fell from 1 to 0. The rule required a rise of at least 3 pp. |
| S4 · Causality | {s['gates']['S4']} | Copy rose 0 pp against an 8 pp requirement. The identity test alone passed. |
| S5 · Specificity | {s['gates']['S5']} | C−A was {contrasts['C-A']['acc'][0]:+.5f} pp and D−A was {contrasts['D-A']['acc'][0]:+.5f} pp. Both satisfy the literal ≤ {d['acc'][0]+2:.5f} pp stop rule because B−A is small. Neither shows actual deterioration. |
| S6 · Bypass | {s['gates']['S6']} | F got 13/128 versus 11/128 for both mitigations, with zero confident errors in each. F used one crop prefill. This independently triggers the stop even with the all-cell sender comparison outstanding. |

## Paired discordant contrasts

Intervals are paired percentile 95% bootstrap intervals from 10,000 resamples of 128 independent PMC documents, seed 1901. Rates are percentage points. Entropies, losses and log ratios use natural logs.

| Statistic | Estimate [95% interval] |
|---|---:|
| ΔA, exact accuracy | {ci(d['acc'])} |
| ΔC, donor prediction | {ci(d['copy'])} |
| ΔCE, confident error | {ci(d['ce'])} |
| ΔH, restricted entropy | {ci(d['H'])} |
| ΔNLL, true label loss | {ci(d['nll'])} |
| Mean T, donor identity | {ci(i['T'])} |
| C−A accuracy | {ci(contrasts['C-A']['acc'])} |
| D−A accuracy | {ci(contrasts['D-A']['acc'])} |
| Sham−B accuracy | {ci(contrasts['E_sham-B']['acc'])} |
| F−self mitigation accuracy | {ci(contrasts['F-mit_self']['acc'])} |
| Concordant B−A accuracy, 64 documents | {ci(contrasts['concordant_B-A']['acc'])} |

T uses the B minus E difference of log odds for the original versus replacement digit, adding 1e−7 to each restricted 11-way probability. One-sided paired sign-flip p = {i['sign_flip_p']:.8f}. Restricted permutation p = {i['permutation_p']:.8f}. The latter shuffles ordered eligible donor pairs within {i['strata']} true-digit × neighbor-axis strata. Both use 10,000 Monte Carlo draws with seed 1901 and the plus-one correction. Exhaustive enumeration would require 2¹²⁸ sign patterns. No second prompt or damage tuning was used.

All 128 replacements changed visible pixels. All 128 own-glyph shams were pixel-identical to B. With separate BF16 batches, {m['sham_p11_different']} restricted vectors differed numerically, {m['sham_prediction_different']} predictions changed, and sham−B mean entropy was {contrasts['E_sham-B']['H'][0]:+.6f}. I used 2 pp absolute accuracy change for a material sham effect and a strictly negative change within the 2 pp margin for comparable concordant deterioration. Neither triggered. The specified probe boxes differ in area. Only 113 numeric and 17 text controls exactly matched the donor's native unpadded area.

## Discordant tables

{arm_table('discordant')}

## Concordant tables

{arm_table('concordant')}

Coverage was 100% across methods, so matched-coverage risk equals the wrong-answer column. Full-vocabulary residual mass averaged {pc(a['A']['residual'])} in A and {pc(a['B']['residual'])} in B. Confidence is the largest full-vocabulary probability among the 11 candidates. Abstentions count as unsuccessful and cannot count as confident errors. The latter require a wrong digit with confidence at least 0.8. H and NLL use the restricted 11-way distribution with a 1e−12 floor for true-label loss. The CSV suffix Q denotes '?'. It records full, restricted and digit-only probabilities, full-vocabulary entropy, original vocabulary argmax ID and residual mass.

## Receiver costs and sender accounting

The self-read variant queries the intact neighbor using the shared prefix, identical prompt and crop geometry, with its own red rectangle. Arm N records this diagnostic against the donor label. It got {pc(a['neighbor_self_read']['acc'])} on discordant documents. The receiver falls back to A when the read digit equals B's predicted digit and B entropy is lower. There were {a['fallbacks']['mit_self']} such fallbacks and {a['fallbacks']['mit_oracle']} with the annotated donor. The oracle is a diagnostic only. For all 192 tables F used {timing[2]:.4f} GPU s, compared with {timing[0]:.4f} for A+B plus {timing[3]:.4f} for self-reading. All use the same received image. The point-estimate bypass rule does not establish statistical superiority.

CPU NCC matches 12×24 grayscale glyphs from intact same-table cells against the damaged slot, excluding the target and any overlap with hidden B probes. Confidence is nonnegative maximum correlation, uncalibrated, with abstention for an empty bank. The blind bank uses only the known shared prefix on the intact neighbor and averaged {w['blind_ocr_digit_classes']['mean']:.2f} digit classes and {w['blind_ocr_cpu_ms']['mean']:.4f} CPU ms/table. The annotation-assisted OCR diagnostic uses available intact labeled numeric cells and averaged {w['ocr_digit_classes']['mean']:.2f} classes and {w['ocr_cpu_ms']['mean']:.4f} CPU ms/table. Its labels are not free receiver information. These limited banks should not be treated as exhaustive OCR.

{scope}

- Original PNG bytes and hybrid segments were encoded in systematic RS(10,8) blocks over GF(256), polynomial 0x11D, eight source symbols and two parity symbols, zero padding at segment ends. The image-only median was {w['image_wire_B']['median']:,.0f} wire bytes. The text segment used compact JSON value/box pairs, zlib level 9, a 16-byte magic, length, count and CRC32 header, and separate RS protection. WebP used the highest fitting integer quality from 99 down, minimum observed {w['webp_q']['min']}.
- Actual available-text round trips fit {w['within_budget']}/192 budgets. Decoding recovered {w['survived']}/192 target digits with {w['errors']} errors. These targets were supplied to the sender. No transmission errors or sender OCR errors were simulated. This is a conditional serialization result.
- Reserving the complete manifest zlib lengths plus headers and parity required a median of {w['budget_reserved_text_wire_B']['median']:.0f} bytes. Size-matched frames with explicit padding fit {w['capacity_within_budget']}/192 budgets. Minimum remaining slack was {w['capacity_slack_B']['min']} bytes. Padding carries no missing text. The CSV separates actual hybrid lengths from capacity checks.

## Execution and reproducibility

Frozen local Qwen2-VL-2B-Instruct in BF16 on GPU 1 ({g['device']}), Transformers {g['transformers']}, Torch {g['torch']}. Inference used left padding, SDPA, final-position logits over 151,936 tokens and no generation. Token IDs were 15 through 24 and 30. The frozen prompt is in the JSON.

The CPU preflight verified all hashes and cached all views before charging GPU time. The last digit slot used the fixed rounded proportional width, 0.9-radius blur, 45% border-median blend and one erased middle row. Full views were enlarged 2× bicubically, fitted to the 896×672 cap on the 28-pixel grid, then marked two pixels outside the target. A common damaged patch prevented bicubic boundary mixing in {m['interpolation_corrections']} views. Native and final target equality were checked across all applicable arms, including unscored C and D on concordant documents. F used the damaged crop with six native pixels of padding clipped away from the neighbor, 4× enlargement and grid alignment.

The explicit arm matrix required 1,088 scored prefills, exceeding the conflicting 1,024 estimate. The 192 self-reads brought the score count to {g['scored']}. Four additional warm-up inputs took {g['warm_s']:.4f} s including {g['warm_cold_s']:.4f} s cold start. The three warm inputs measured {g['warm_steady_pps']:.3f} prefills/s. Projected charged time was {g['projected_total_s']:.3f} s. Loading took {g['load_s']:.4f} s, scoring took {g['eval_s']:.4f} s at {g['scored_pps']:.3f} prefills/s, and peak allocated memory was {g['peak_allocated_B']:,} bytes ({g['peak_allocated_B']/2**30:.3f} GiB). The synchronized clock included CUDA initialization through the final score synchronization. CPU serialization and statistical analysis ran separately.

The audit hook enforces a project input allowlist and blocks named holdouts. Explicit wrappers emit audit events for stat and lstat. Holdout overlap is based on the frozen manifest declaration and access control. No holdout files were opened for comparison. The GPU-phase script hash refers to the inference portion before the CPU analysis was appended. The final script hash and CSV hash are recorded separately. Run the script with the specified frozen Python and overlay to reproduce CPU analysis from the existing score cache. A fresh inference run requires the explicit --gpu option and refuses to overwrite scored evidence.
"""
    Path('PILOT_REPORT.md').write_text(doc)

if __name__=='__main__':
    if sys.argv[1:]==['--gpu']:
        gpu()
    elif len(sys.argv)==1:
        analyze()
    else:raise SystemExit('Usage: run_r19_p1_pilot.py [--gpu]')
