"""Standalone receiver timings, one synchronized wall interval per invocation."""
from evaluate import *

def rowname(k,mode,m):
    return f'K{k}/{mode}/{m}'

@torch.no_grad()
def bench(project,model,channels,src,ex,k,mode,m):
    db=7
    y,r,t,ids,audit=waveform(src,ex,db,k)
    # Preformat the received header before timing. No source RMS passed to zero-bit receivers.
    tr=LOCK[str(db)]
    lo,hi=math.log(tr['train_min']),math.log(tr['train_max'])
    if mode in (Q6,Q8):
        levels=2**BITS[mode]-1
        header=(((r.log()-lo)/(hi-lo)).clamp(0,1)*levels).round().byte()
    elif mode==E:
        header=r
    else:
        header=None
    def rx(obs,h,oracle):
        if mode in (Q6,Q8):
            scale=(h.float()*((hi-lo)/levels)+lo).exp()
        elif mode==E:
            scale=h
        else:
            scale=obs.real.new_full((len(obs),1),tr['train_mean'])
        z,pilots,mask=split_pilots(obs,k)
        if not k:
            a=once(project,z,scale,db,0,m,oracle)
        elif m==PO:
            a=oracle
        elif m==ML:
            a=pilots.sum(-1).angle()
        else:
            a=(hybrid(coarse(project,z,scale,db,H,mask),pilots) if m==H
               else pilots.sum(-1).angle())
            a=refine(project,z,scale,db,a,mask,pilots)
        if mode==CAL:
            scale=calibrate_rms(project,z,scale,db,a,mask)
        return swinjscc_decode(model,channels,payload(z,a),scale,256,db,batch_size=16)
    results={}
    for bs,reps in [(1,40),(16,6)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        sel=np.random.default_rng(71143).permutation(len(y))[:(reps+2)*bs].reshape(-1,bs)
        samples=[]
        for s in sel:
            obs=y[s]
            h=None if header is None else header[s]
            oracle=t[s] if m in (O,PO) else None
            torch.cuda.synchronize()
            start=time.perf_counter_ns()
            rec=rx(obs,h,oracle)
            torch.cuda.synchronize()
            samples.append((time.perf_counter_ns()-start)/1e6)
            assert rec.isfinite().all()
            del rec
        times=np.array(samples[2:])
        results[f'batch{bs}']=dict(warmups=2,reps=reps,ms=times.tolist(),
            p50_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),
            mean_ms_per_frame=float(times.mean()/bs),fps=float(bs*1000/times.mean()),
            row_indices=sel[2:].tolist(),peak=peak())
        assert peak()['reserved_GiB']<12
    return results
if __name__=='__main__':
    src=load(C/'encoded.pt')
    p=Projection()
    model,channels=load_official_swinjscc()
    path=C/'timings.json'
    times=json.loads(path.read_text()) if path.exists() else {}
    for ex,db,k,mode in configurations():
        if db!=7:
            continue
        for m in methods(ex,k,mode):
            name=rowname(k,mode,m)
            if name in times:
                continue
            times[name]=bench(p,model,channels,src,ex,k,mode,m)
            put(times,'timings.json')
            print(name,time.asctime(),times[name]['batch1']['p50_ms'],times[name]['batch16']['fps'])
