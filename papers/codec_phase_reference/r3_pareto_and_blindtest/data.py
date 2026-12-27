from base import *

DB=(4,7,10)
KS=(0,1,2,4,8,16)
SUB=list(range(60))+list(range(120,160))
def pilot_ids(k):
    return [64*(14+j%2)+(7+29*j)%64 for j in range(k)]
def prepare():
    assert (C/'lock.json').exists()
    model,ids=load_official_swinjscc(256)
    diag=load(SWIN_DATA/'coco.pt')
    assert diag['ids']==ids[:32]
    old=[digest(x) for n in ('coco','kodak','imagenet') for x in load(SWIN_DATA/f'{n}.pt')['rgb']]
    rgb=torch.cat([load_coco_blindtest(120), load_openimages_blindtest(80)])
    imgids=[digest(x) for x in (255*rgb).round().byte()]
    assert len(set(imgids))==200 and not set(imgids).intersection(old)
    print('source audit passed')
    put(dict(sources=imgids,diagnostics=old,nested=ids[:32]),'sources.json')
    out=dict(rgb=rgb)
    for db in DB+(1,):
        out[db]=tuple(v.cpu() for v in swinjscc_encode(model,ids,rgb,32,db,12))
        print('encoded',db,peak())
    save(out,C/'encoded.pt')
def waveform(src,experiment,db,k=0):
    sub=experiment==2 or db==1
    ids=SUB if sub else list(range(200))
    x,rms=[v[ids].cuda() for v in src[db]]
    z=pack(x)
    assert torch.equal(unpack(z),x)
    n=3 if sub else 5
    audit=dict(n_images=len(x),n_seeds=n,total_symbols=z[0].numel(),data_symbols=4096-4*k,
               pilot_symbols=4*k,mask=pilot_ids(k))
    assert z.shape[1:]==(4,16,8,8) and len(set(pilot_ids(k)))==k
    if experiment==2:
        z=z.to(torch.complex128).flatten(2)
        z[:,:,pilot_ids(k)]=0
        z=z*((1024-k)/z.abs().square().sum(-1,keepdim=True)).sqrt()
        data=z.abs().square().sum(-1)
        z[:,:,pilot_ids(k)]=1
        assert (z[:,:,pilot_ids(k)]==1).all()
        energy=z.abs().square().sum(-1)
        audit.update(max_abs_payload_error=(data-(1024-k)).abs().max().item(),
                     max_abs_quadrant_error=(energy-1024).abs().max().item(),
                     max_abs_energy_error=(energy.sum(1)-4096).abs().max().item())
        assert max(v for key,v in audit.items() if key.startswith('max_abs'))<1e-5
        z=z.reshape(-1,4,16,8,8)
    else:
        assert k==0
    y=[]; truth=[]; hashes=[]
    for s in range(n):
        seed=3200000+100000*experiment+100*db+s
        gen=torch.Generator(device='cuda').manual_seed(seed)
        t=torch.rand((len(x),4),device='cuda',generator=gen)*(2*math.pi)
        noise=torch.randn(z.shape,dtype=torch.complex64,device='cuda',generator=gen)*10**(-db/20)
        hashes.append(dict(seed=seed,truth=digest(t),noise=digest(noise)))
        truth.append(t)
        y.append((rotate(z,t.double() if experiment==2 else t)+noise).to(torch.complex64))
    y=torch.cat(y)
    audit.update(draws=hashes,received=digest(y),tx=digest(z))
    return y,rms.repeat(n,1),torch.cat(truth),ids*n,audit
if __name__=='__main__':
    prepare()
    e=ImageEvaluator()
    x=load(C/'encoded.pt')['rgb'][:16].cuda()
    print(e.dino_features(x).shape,e.lpips_fn(x,x,normalize=True).max(),peak())
