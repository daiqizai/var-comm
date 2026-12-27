from receiver import *

def configurations():
    for db in DB+(1,):
        yield 1,db,0,E
    for mode in BITS:
        for db in DB:
            for k in (KS if mode==E else (0,2)):
                yield 2,db,k,mode

def methods(ex,k,mode):
    if ex==1:
        return list(C1)
    if mode!=E:
        return [ZR] if not k else [ML,J]
    return [PO,ZA,ZR] if not k else [PO,ML,J]+([H] if k<=4 else [])

def key(ex,db,k,mode):
    return f'c{ex}-{db}-k{k}-{mode}'

def estimate(p,src,ex,db,k,mode):
    y,r,t,ids,audit=waveform(src,ex,db,k)
    z,pilots,mask=split_pilots(y,k)
    rms=scalar(r,db,mode)
    out=dict(truth=t.cpu(),source=ids,audit=audit,rms_ref=r.cpu(),est={},rms={})
    ms=methods(ex,k,mode)
    if not k and mode==E:
        angles,losses,starts=blind(p,y,rms,db,ex==1)
        out.update(alarm_loss=losses.cpu(),starts={m:v.cpu() for m,v in starts.items()})
    else:
        angles={}
    if mode==CAL:
        fixed=load(C/(key(ex,db,k,FIX)+'.pt'))
        assert fixed['audit']==audit
        angles={m:v.cuda() for m,v in fixed['est'].items()}
    for method in ms:
        if method not in angles:
            angles[method]=torch.cat([once(p,y[i],rms[i],db,k,method,t[i] if method in (O,PO) else None)
                                      for i in batches(len(y))])
        a=angles[method]
        assert a.isfinite().all()
        if mode==CAL:
            rr=torch.cat([calibrate_rms(p,z[i],rms[i],db,a[i],mask) for i in batches(len(y))])
        else:
            rr=rms
        out['est'][method]=a.cpu()
        out['rms'][method]=rr.cpu()
    return out

@torch.no_grad()
def metrics(src,config,out,model,channels,ev,emb):
    ex,db,k,mode=config
    y,r,t,ids,audit=waveform(src,ex,db,k)
    assert audit==out['audit'] and ids==out['source'] and torch.equal(t.cpu(),out['truth'])
    z,_,_=split_pilots(y,k)
    res={}
    for m,ap in out['est'].items():
        a=ap.cuda()
        rr=out['rms'][m].cuda()
        rows=[]
        for sl in batches(len(y)):
            ref=src['rgb'][ids[sl]].cuda()
            rec=swinjscc_decode(model,channels,payload(z[sl],a[sl]),rr[sl],256,db,16)
            psnr=-10*(ref-rec).square().mean((1,2,3)).clamp_min(1e-12).log10()
            with torch.amp.autocast('cuda',dtype=torch.float16):
                lp=ev.lpips_fn(ref,rec,normalize=True).float().flatten()
            dino=(emb[ids[sl]]*ev.dino_features(rec)).sum(1)
            rows.append(torch.stack((psnr,lp,dino),1))
        res[m]=torch.cat(rows).cpu()
        assert res[m].isfinite().all()
    return res

def main():
    src=load(C/'encoded.pt')
    p=Projection()
    model,channels=load_official_swinjscc()
    ev=ImageEvaluator()
    emb=ev.dino_features(src['rgb'],16)
    print('ready',peak())
    for config in configurations():
        name=key(*config)
        path=C/(name+'.pt')
        t0=time.monotonic()
        if not path.exists():
            print('start',name,time.asctime())
            out=estimate(p,src,*config)
            save(out,path)
        else:
            out=load(path)
        if 'metrics' not in out:
            out['metrics']=metrics(src,config,out,model,channels,ev,emb)
            out['peak']=peak()
            out['elapsed']=time.monotonic()-t0
            save(out,path)
        print('done',name,round(out['elapsed'],2),out['peak'])
if __name__=='__main__':
    main()
