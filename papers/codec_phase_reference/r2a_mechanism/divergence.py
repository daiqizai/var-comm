"""Replay Phase Analysis failures exactly, rank a blind short list with shared probes."""
from core import *
from tier12_common.backbones import _swin_mod
from mixture import mixture
REF=json.loads((TRACK/'phase_analysis/gpu_verification_results.json').read_text())
FAIL=REF['full_4096_grid_audit_on_56_failed_frames']['per_frame']
assert len(FAIL)==56 and sum(row['grid_margin_Delta']<0 for row in FAIL)==2

def fp_cycle(net,ids,y,s,db):
    e,d=net.encoder,net.decoder
    n=len(y)
    snr=y.new_full((n,1),db)
    z=y*math.sqrt(2)*s[:,:,None,None]
    z=z.new_zeros(n,320,16,16).index_copy_(1,ids,z)
    z=_swin_mod(d,z.flatten(2).transpose(1,2).contiguous(),snr)
    for layer in d.layers:z=layer(z)
    rgb=z.view(n,256,256,3).permute(0,3,1,2).clamp(0,1)
    z=e.patch_embed(rgb)
    for layer in e.layers:z=layer(z)
    z=_swin_mod(e,e.norm(z),snr,'1')
    z=_swin_mod(e,z,t.full_like(snr,32))
    z=z.transpose(1,2).reshape(n,320,16,16).index_select(1,ids)
    assert z.dtype==t.float32
    return z*norm(z)

def half_grid(project,y,s,db,a):
    return t.cat([modelfun(project,y.expand(len(c),-1,-1,-1,-1).contiguous(),s.expand(len(c),-1).contiguous(),db)(c)
                  for c in a.split(128)])

def rerank(net,ids,y,s,db,a,seed,step=.01):
    t.backends.cuda.matmul.allow_tf32=t.backends.cudnn.allow_tf32=False
    u=unpack(rotate(y,-a))
    rng=t.Generator(device='cuda').manual_seed(seed)
    z=t.randint(2,(8,1,32,16,16),device='cuda',generator=rng).float()*2-1
    def forward(x):
        return t.cat([fp_cycle(net,ids,c,s.expand(len(c),-1),db) for c in x.split(32)])
    f=forward(u)
    plus,minus=forward(t.cat((u+step*z,u-step*z)).flatten(0,1)).view(16,len(a),32,16,16).chunk(2)
    div_probes=((plus-minus)*z/(2*step)).mean((2,3,4))
    j=(f-u).square().mean((1,2,3))
    t.backends.cuda.matmul.allow_tf32=t.backends.cudnn.allow_tf32=True
    return j,div_probes

def frame(project,net,ids,y,s,phi,rec,num):
    db=rec['db']
    grid=t.cartesian_prod(*[t.arange(8,device='cuda')]*4)
    a=(grid.double()*pi/4).float()
    dst=LOCAL/f'grid{num}.pt'
    if not dst.exists(): save(dst,J=half_grid(project,y,s,db,a))
    J=load(dst)['J'].cuda()
    good=((a-phi).cos()>math.cos(pi/4)).all(1)
    assert int(good.sum())==16
    def arg(mask):return J.masked_fill(~mask,t.inf).argmin().item()
    ig,ib=arg(good),arg(~good)
    delta=float(J[ib]-J[ig])
    assert delta*rec['grid_margin_Delta']>0,(delta,rec)
    ix=J.argsort()[:8].tolist()
    # Additional witnesses are for offline diagnosis only.
    ix+= [i for i in (ig,ib) if i not in ix]
    seed=20261227+num
    j,p=rerank(net,ids,y,s,db,a[ix],seed)
    def evaluate(cost,k):
        ok=good[ix[:k]]
        val=cost[:k]
        which=val.argmin().item()
        margin=float(val[~ok].min()-val[ok].min()) if ok.any() and (~ok).any() else None
        return dict(winner=which,success=bool(ok[which]),delta=margin)
    rho=10**(db/10)
    corrected=j+p.mean(0)/rho
    data=dict(dataset=rec['dataset'],db=db,index=rec['index'],seed=seed,phi=phi.tolist(),
              delta_ref=rec['grid_margin_Delta'],delta_fp16=delta,grid_index=grid[ix].tolist(),
              good=good[ix].tolist(),J_half=J[ix].tolist(),J=j.tolist(),probe_div_per_dim=p.tolist(),
              J_corr=corrected.tolist(),top8_J=evaluate(j,8),top8_Jcorr=evaluate(corrected,8),
              top8_Jcorr4=evaluate(j+p[:4].mean(0)/rho,8),
              diagnostic_J=evaluate(j,len(ix)),diagnostic_Jcorr=evaluate(corrected,len(ix)))
    if delta<0:
        _,p2=rerank(net,ids,y,s,db,a[ix],seed,.005)
        data.update(top8_half_step=evaluate(j+p2.mean(0)/rho,8),probes_half_step=p2.tolist())
    return data

def landscape(project,y,s,phi,rec):
    name,db,i=rec['dataset'],rec['db'],rec['index']
    axis=t.linspace(-pi,pi,66,dtype=t.float64,device='cuda')[1:]
    offsets=t.cartesian_prod(axis,axis).float()
    xy=phi[:2]+offsets
    out=dict(dataset=name,db=db,index=i,truth=phi.tolist(),axis_rad=axis.tolist(),
             row='a0-phi0',column='a1-phi1',Delta=rec['delta_fp16'],grid_min_q=rec['grid_index'][0])
    for key,z in [('initial',phi[2:]*0),('true',phi[2:])]:
        a=t.cat([xy,z.expand(len(xy),2)],1)
        ref=t.cat([phi[:2]+t.cartesian_prod(*[phi.new_tensor([0,pi])]*2),z.expand(4,2)],1)
        assert t.equal(a[-1],ref[-1])
        # Both lists include (pi,pi). Evaluate that point once in the same final batch.
        scores=half_grid(project,y,s,db,t.cat([a[:-1],ref]))
        J=t.cat([scores[:-4],scores[-1:]]).reshape(65,65)
        ix=int(J.argmin())
        out[key]=dict(fixed_a23=z.tolist(),J=J.tolist(),minimum_ij=[ix//65,ix%65],
                      exact_0_pi=scores[-4:].reshape(2,2).tolist())
    base=load(file('base',name,db))
    path=t.cat([base['path'][i],base['pool'][i,53:]]).cuda()
    out.update(path_rad=path.tolist(),path_error_rad=t.angle(t.polar(t.ones_like(path),path-phi)).tolist(),
               path_J=half_grid(project,y,s,db,path).tolist())
    return out

@t.no_grad()
def main():
    with t.enable_grad():dumps(LOCAL/'mixture.json',mixture())
    project=Projection()
    net,_=load_official_swinjscc(256)
    rows=[]
    for num,rec in enumerate(FAIL):
        dst=LOCAL/f'failed{num}.json'
        if not dst.exists():
            name,db,i=rec['dataset'],rec['db'],rec['index']
            y,s,phi,_=get(name,db,load(SWIN_DATA/f'{name}.pt'))
            row=frame(project,net,project.ids,y[i:i+1],s[i:i+1],phi[i],rec,num)
            dumps(dst,row)
            log(num,name,db,i,row['delta_fp16'],row['top8_Jcorr'])
        rows.append(json.loads(dst.read_text()))
    slices=[]
    for want in [1,-1]:
        for row,rec in zip(rows,FAIL):
            if row['delta_fp16']*want<=0:continue
            name,db,i=row['dataset'],row['db'],row['index']
            base=load(file('base',name,db))
            y,s,phi,_=get(name,db,load(SWIN_DATA/f'{name}.pt'))
            ok=((base['path'][i].cuda()-phi[i]).cos()>.70710678).all(-1)
            if want==1 and (rec['reverse_revisit_bad'] or bool(ok[5]) or not bool(ok[8])):continue
            slices.append(landscape(project,y[i:i+1],s[i:i+1],phi[i],row))
            log('slice',name,db,i)
            break
    assert len(slices)==2
    dumps(LOCAL/'slices.json',slices)
if __name__=='__main__': main()
