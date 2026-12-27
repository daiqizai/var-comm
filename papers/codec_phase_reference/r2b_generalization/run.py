"""Held-out evaluation, refusing unmatched or incomplete dev manifests."""
from receiver import *
from lock import snapshot
from design import *
import sys
@torch.no_grad()
def evaluate(m,x,c,manifest,manifest_sha):
    torch.cuda.reset_peak_memory_stats()
    start=time.time()
    kind,k,db,g,layout,mode=c
    m.configure(k,db)
    split='test' if mode=='flip2' else 'b3'
    x,z,r,b,y,phi,channel_audit=channel(m,x,split,g,layout)
    n=len(x)
    size=dict(swin=29,standard=87,odd=87,vae=6)[kind] if n==174 else 25
    cycle=Cycle(m,size)
    a,trace=blind(cycle,y,r,b,g,mode)
    del cycle
    pilot_seed=channel_audit['seed']+2
    src=torch.polar(torch.ones_like(phi),phi)
    noise=torch.randn((n,g,8),dtype=torch.complex64,device='cuda',
                      generator=torch.Generator(device='cuda').manual_seed(pilot_seed))
    pilot_y=src[:,:,None]+noise*10**(-db/20)
    estimates={'blind':a}
    if mode=='flip2': estimates.update(pilot_variants(a,pilot_y))
    def psnr(u):
        vals=[mse(m.rgb(i,j),t) for i,j,t in zip(u.split(m.bs),r.split(m.bs),x.split(m.bs))]
        return (-10*torch.cat(vals).log10()).tolist()
    known=psnr(rotate(y,-phi,b))
    clean=psnr(z)
    methods={}
    for name,est in estimates.items():
        image_psnr=psnr(rotate(y,-est,b))
        methods[name]=dict(estimate_rad=est.tolist(),psnr_db=image_psnr)
    dev=manifest['dev'][dev_id(c)]
    assert sha(m.ckpt)==dev['checkpoint_sha256']
    v=dict(cell=label(c),codec=NAMES[kind] if k==32 or kind=='vae' else f'Frozen_SwinJSCC_k{k}',
           k_ch=k,snr_db=db,G=g,packing=layout,mode=mode,images=n,
           symbols=k*m.side**2//2,symbols_per_block=k*m.side**2//(2*g),
           receiver_snr_cond=m.cond if kind!='vae' else None,
           dev_id=dev_id(c),prediction_manifest_sha256=manifest_sha,
           prediction=dev['prediction'],phase_rad=phi.tolist(),channel=channel_audit,
           clean_psnr_db=clean,known_phase_psnr_db=known,methods=methods,trace=trace,
           peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,wall_s=time.time()-start)
    if mode=='flip2':
        v.update(pilot_seed=pilot_seed,pilot_mean2_ri=torch.view_as_real(pilot_y[:,:,:2].mean(2)).tolist(),
                 pilot_mean8_ri=torch.view_as_real(pilot_y.mean(2)).tolist())
    return v
def main():
    manifest=json.loads(Path('predictions.json').read_text())
    assert manifest==snapshot()
    manifest_sha=sha('predictions.json')
    out=Path('blind')
    out.mkdir(exist_ok=True)
    x=images('test')
    splits={s:fingerprints(images(s)) for s in ('train','dev')}
    splits['test']=fingerprints(x)
    assert all(not set(splits[i]).intersection(splits[j]) for i,j in (('train','dev'),('dev','test'),('train','test')))
    dump(splits,'images.json')
    x=x.cuda()
    for kind in sys.argv[1:] or ['standard','odd','swin','vae']:
        m=Model(kind)
        if kind=="vae": stable_vae(m)
        for c in cells():
            if c[0]!=kind: continue
            path=out/(label(c)+'.json')
            if path.exists():
                assert json.loads(path.read_text())['prediction_manifest_sha256']==manifest_sha
                continue
            print('start',label(c),time.strftime('%T'))
            row=evaluate(m,x,c,manifest,manifest_sha)
            dump(row,path)
            err=np.asarray(row['methods']['blind']['estimate_rad'])-row['phase_rad']
            metrics=phase_witness_metrics(err,c[2])
            print(label(c),'s',round(row['wall_s'],1),'GB',round(row['peak_reserved_GiB'],1),
                  'frame',round(metrics['frame_all_lt45'],4),'K2',round(metrics['K_2_unit_pilots'],3))
        del m
        torch.cuda.empty_cache()
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()): main()
