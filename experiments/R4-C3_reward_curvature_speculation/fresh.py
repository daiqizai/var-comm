"""Compute all 48 x 4 x 8 true previews independently for rehearsal only."""
from live import Renderer,sync,clock,dump,torch,CK,Path,profile,seed,signal,subprocess,time,json,csv,os
from transformers import Dinov2WithRegistersModel
import torch.nn.functional as F
def rehearse():
    gpu=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=name,memory.free,uuid','--format=csv,noheader,nounits'],text=True).strip()
    assert 'A800' in gpu and int(gpu.split(',')[1])>=30720 and os.environ['CUDA_VISIBLE_DEVICES']=='1'
    assert not Path('fresh_start.json').exists()
    prior=json.loads(Path('gpu_end.json').read_text())['seconds']
    assert prior<370
    start=clock()
    signal.alarm(int(580-prior))
    dump('fresh_start',dict(gpu=gpu,time=time.time()))
    model=Renderer()
    dino=Dinov2WithRegistersModel.from_pretrained(str(CK/'dinov2_wreg_base'),dtype=torch.float16,local_files_only=True).cuda().eval()
    mu=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    sync()
    elapsed=lambda:(clock()-start)/1e9
    init=elapsed()
    print('setup',init,flush=True)
    # Chunk VAE and encoder only. Every branch executes all its sequential
    # diffusion steps and is compared with its own reference.
    latent=[]
    for i in profile['seeds']:
        noise=torch.randn((4,64,64),device='cuda',dtype=torch.float16,generator=torch.Generator(device='cuda').manual_seed(seed(i)))
        state=[noise]*4
        for k in range(8):
            state,x=model.advance(*model.prepare(range(4),state,[k]*4))
            latent.append(x)
    sync()
    denoise=elapsed()-init
    print('denoise',denoise,flush=True)
    batch=16
    feats=[]
    for n,z in enumerate(torch.cat(latent).split(batch)):
        x=model.vae.decode(z.contiguous(memory_format=torch.channels_last)/model.vae.config.scaling_factor,return_dict=False)[0]
        img=F.interpolate((x.float()/2+.5).clamp(0,1),size=(256,256),mode='bicubic',antialias=True)[:,:,16:240,16:240]
        feat=dino(pixel_values=((img-mu)/std).half()).last_hidden_state[:,0].float()
        feats.append(F.normalize(feat))
        if n%12==11:
            sync()
            print('batches',n+1,elapsed(),flush=True)
    features=torch.cat(feats).reshape(48,8,4,-1)
    scores=(features*features[:,7:]).sum(-1).clamp(0,1).cpu()
    assert torch.isfinite(scores).all() and scores[:,7].min()>.999
    with open('fresh_dev_scores.csv','x') as f:
        out=csv.writer(f)
        out.writerow(['episode','action','step','cosine'])
        for i in range(48):
            for a in range(4):
                for k in range(8):
                    out.writerow([i,a,k+1,scores[i,k,a].item()])
    sync()
    duration=elapsed()
    dump('fresh_end',dict(seconds=duration,total_gpu=prior+duration,init=init,denoise=denoise,means=scores.mean((0,2)).tolist(),peak=torch.cuda.max_memory_allocated()))
    signal.alarm(0)
with torch.inference_mode(): rehearse()
