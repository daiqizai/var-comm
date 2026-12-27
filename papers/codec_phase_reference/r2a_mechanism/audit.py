"""Build public numerical record from internal tensors with paired and pinning checks."""
from core import *
from low import MODELS
from divergence import FAIL
import hashlib
OUT=ROOT/'results/phase_ref_r2a_mechanism.json'
CP='CodecPilot_RevisitFlip2'
AX='CodecPilot_Single'
PREFIX=['True_Prefix','Zero_Init_Prefix','Random_Prefix']
GROUPS=[(name,db) for name in SIZES for db in DB]
NAMES=np.repeat(list(SIZES),[3*n for n in SIZES.values()])
DBS=np.concatenate([np.full(SIZES[k],db) for k,db in GROUPS])

def arr(mode,key,groups=GROUPS):
    return np.concatenate([load(file(mode,name,db))[key].numpy() for name,db in groups])
def raw(k):return json.loads((LOCAL/(k+'.json')).read_text())
def manifest():
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
        return h.hexdigest()
    paths=[SWIN_DATA/(name+'.pt') for name in ['train',*SIZES]]
    paths+=[TRACK/'phase_analysis/gpu_verification_results.json',TRACK/'protocol.py',
            TRACK/'optimize.py',HERE.parent/'common_protocol.py']
    paths+=[CACHE/f'A-{n}-{db}.pt' for n,db in GROUPS]
    return dict(sha256={str(p.relative_to(ROOT)):digest(p) for p in paths},
                torch=str(t.__version__),cuda=t.version.cuda,physical_gpu=1,device=t.cuda.get_device_name(),
                quadrants=['TL','TR','BL','BR'],angle_unit='radian',threshold_unit='degree',
                rate_unit='fraction except template power percent',K2='by_snr_db.K_2_unit_pilots',
                n_real=8192,noise_real_variance='0.5 * 10**(-db/10)',train_size=3500,
                shrinkage_target_weight=.75,adam_steps=12,shared_65='53 cycle points plus 12 cycle updates',
                shared_76='64 uniform angles plus 12 cycle updates for each quadrant, others zero',
                axis_order='sample, quadrant, prefix',prefix_order=PREFIX,
                divergence=dict(t=.01,probes=8,probe_distribution='shared Rademacher',top=8,precision='FP32 without TF32'))
def angle(x):return np.angle(np.exp(1j*np.asarray(x,dtype=float)))
def geterr(est,phi):return angle(est.astype(float)-phi)
def stats(e,db=None,**aux):
    assert np.isfinite(e).all()
    r=phase_witness_metrics(e,db if db else 4)
    if db is None:
        r={k:v for k,v in r.items() if not k.startswith(('L_','K_'))}
    r.update(n_frames=len(e),n_blocks=e.size,
             frame_fail_count=int((abs(e)>=pi/4).any(1).sum()),
             half_turn_count=int((abs(e)>=3*pi/4).sum()),wrong_sign_count=int((abs(e)>=pi/2).sum()),
             block_mod_pi_lt10=float((abs(angle(2*e))<pi/9).mean()))
    for k,v in aux.items():
        r[k]=float(v.mean())
        if k=='psnr':r['psnr_p05']=float(np.percentile(v,5))
        if k=='Jtrue':r['Jtrue_median']=float(np.median(v))
    return r
def summary(e,**aux):
    def sub(sel,db=None):
        return stats(e[sel],db,**{k:v[sel] for k,v in aux.items()})
    assert len(e) in (600,1122)
    d=DBS[:len(e)]
    names=NAMES[:len(e)]
    return dict(overall=sub(slice(None)),by_snr_db={db:sub(d==db,db) for db in DB},
                by_dataset={name:{db:sub((names==name)&(d==db),db) for db in DB} for name in np.unique(names)})
def paired(z):
    """Stratified image bootstrap. Average the 3 repeated channels of a source together."""
    rng=np.random.default_rng(12027)
    res=np.zeros(5000)
    for name,n in SIZES.items():
        v=z[NAMES==name].reshape(3,n).mean(0)
        res+=v[rng.integers(n,size=(5000,n))].sum(1)/374
    return dict(delta=float(z.mean()),lower=float(np.percentile(res,2.5)),upper=float(np.percentile(res,97.5)))
def curve(m,labels):
    cuts=[-.02,-.01,0,.005,.01,.02,.03,.04,.05,.06,.08,.1]
    ix=np.digitize(m,cuts)
    def part(sel):
        n=int(sel.sum())
        if n==0:return dict(n=0)
        return dict(n=n,mean_m_pi=float(m[sel].mean()),positive=float((m[sel]>0).mean()),
                    wrong_sign={k:dict(count=int(w[sel].sum()),rate=float(w[sel].mean())) for k,w in labels.items()})
    bins=[part(ix==k) for k in range(len(cuts)+1)]
    assert sum(b['n'] for b in bins)==4488
    return dict(edges=cuts,bins=bins,overall=part(np.ones_like(m,bool)),by_snr_db={db:part(DBS==db) for db in DB})
def checkdiv():
    rows=[raw(f'failed{i}') for i in range(56)]
    for r,ref in zip(rows,FAIL):
        assert all(r[k]==ref[k] for k in ('dataset','db','index'))
        assert abs(r['delta_fp16']-ref['grid_margin_Delta'])<1e-6
        assert len(r['probe_div_per_dim'])==8
        corr=np.array(r['J'])+np.array(r['probe_div_per_dim']).mean(0)*10**(-r['db']/10)
        np.testing.assert_allclose(corr,r['J_corr'],rtol=1e-6)
        assert r['top8_Jcorr']['winner']==int(corr[:8].argmin())
    def outcomes(key):
        w=[r[key]['success'] for r in rows]
        start=[r['top8_J']['success'] for r in rows]
        return dict(success=sum(w),rescued=sum(b and not a for a,b in zip(start,w)),
                    harmed=sum(a and not b for a,b in zip(start,w)))
    return dict(mixture=raw('mixture'),per_frame=rows,
                coverage=sum(any(r['good'][:8]) for r in rows),
                both_classes=sum(any(r['good'][:8]) and not all(r['good'][:8]) for r in rows),
                outcomes={k:outcomes(k) for k in ['top8_J','top8_Jcorr','top8_Jcorr4','diagnostic_J','diagnostic_Jcorr']})
def main():
    phi=arr('base','phi')
    E={}
    def record(tag,u):
        e=geterr(u,phi[:len(u)])
        E[tag]=e.tolist()
        return e
    old=np.concatenate([load(CACHE/f'A-{n}-{d}.pt')['phase'].numpy() for n,d in GROUPS])
    path=arr('base','path')
    pool=arr('base','pool')
    sco=arr('base','scores')
    assert pool.shape==(1122,65,4) and sco.shape==(1122,65)
    idx=np.arange(len(phi))
    base=record(CP,arr('base','est'))
    coarse=record('0123',path[:,4])
    first=record('0123_Adam',old)
    assert {(str(NAMES[j]),int(DBS[j]),int(sum((NAMES[:j]==NAMES[j])&(DBS[:j]==DBS[j]))))
            for j in np.where((abs(coarse)>=pi/4).any(1))[0]}=={(r['dataset'],r['db'],r['index']) for r in FAIL}
    base_aux={k:arr('base',k) for k in ['Jtrue','psnr']}
    intact=summary(base,**base_aux)
    assert intact['overall']['frame_fail_count']==4 and (abs(base)<pi/18).all(1).sum()==1037
    assert abs(intact['overall']['psnr']-26.547)<.001
    axis=record(AX,arr('axis','axis_est'))
    sym=record('F_plus',arr('axis','sym_est'))
    singlepool=np.concatenate([np.broadcast_to(np.arange(64)*pi/32,(1122,4,64)),arr('axis','axis_path')],2)
    axscore=arr('axis','axis_scores')
    assert axscore.shape==singlepool.shape==(1122,4,76)
    def pick(a,c):
        return np.take_along_axis(a,c.argmin(2)[:,:,None],axis=2).squeeze(2)
    rec={k:{} for k in ['own_four','own_single','shared_65','shared_76','shared_53','shared_64','own_coarse_four']}
    rec['own_four'][CP]=intact
    rec['own_single'][AX]=summary(axis)
    for count in [53,65]:
        rec[f'shared_{count}'][CP]=summary(record(f'pool{count}_cycle',pool[idx,sco[:,:count].argmin(1)]))
    for count in [64,76]:
        rec[f'shared_{count}'][AX]=summary(record(f'pool{count}_cycle',pick(singlepool,axscore[:,:,:count])))
    rec['own_coarse_four'][CP]=summary(record('rev_coarse',path[:,8]))
    rec['direct']=summary(record('direct_MF',arr('low','direct')))
    rec['analytic_independent_gaussian']=summary(record('exact_axis',arr('low','exact_axis')))
    rec['fit']={db:load(file('low','coco',db))['audit'] for db in DB}
    rec['max_gaussian_opposite_gap']=max(float(load(file('low',n,d))['sign_gap']) for n,d in GROUPS)
    low_margins={}
    for i,name in enumerate(MODELS):
        for scheme,key in zip(['own_four','own_single','shared_65','shared_76','shared_53','shared_64','own_coarse_four'],
                              ['est','axis','shared','axis_shared','shared53_','grid','coarse']):
            pred=arr('low',key+str(i))
            e=record(f'{scheme}_{name}',pred)
            rec[scheme][name]=summary(e)
            if scheme=='shared_65':np.testing.assert_array_equal(pool[idx,arr('low',f'idx{i}')],pred)
            if scheme=='shared_76':
                chosen=np.take_along_axis(singlepool,arr('low',f'axis_idx{i}')[:,:,None],axis=2).squeeze(2)
                np.testing.assert_allclose(chosen,pred,atol=1e-10,rtol=0)
        low_margins[name]=arr('low',f'margin{i}').tolist()
    zm=record('zm',arr('zm','est'))
    zm_aux={k:arr('zm',k) for k in base_aux}
    hidden=record('hidden',arr('hidden','est'))
    signs=arr('hidden','sign')
    effective=record('hidden_effective',arr('hidden','est')-pi*(signs<0))
    assert np.allclose(angle(2*(hidden-effective)),0,atol=1e-12)
    for k in ('zm','hidden'):np.testing.assert_array_equal(arr(k,'phi'),phi)
    symgap=float(arr('axis','sym_gap').max())
    identity=float(arr('axis','identity_error').max())
    assert symgap==0 and identity<2e-6
    assert (abs(angle(2*hidden))<pi/9).mean()>.95
    assert max(abs((abs(x)<pi/2).mean()-.5) for x in [sym,hidden,np.asarray(E['own_four_'+MODELS[1]])])<.03
    assert np.max(abs(arr('zm','energy')-4096))<.005
    A2=dict(intact=intact,mean_removed=summary(zm,**zm_aux),template_power=raw('power'),
            F_plus=summary(sym),symmetry_max_abs_J_gap=symgap,hidden_physical=summary(hidden),
            hidden_effective=summary(effective),hidden_minus_count=int((signs<0).sum()),
            paired_ZM_minus_intact=dict(psnr=paired(zm_aux['psnr']-base_aux['psnr']),
              **{f'frame_lt{q}':paired((abs(zm)<math.radians(q)).all(1).astype(float)-
                        (abs(base)<math.radians(q)).all(1)) for q in [45,10]}))
    A3={}
    for mode,label in zip(['base','perm','mosaic'],['Intact_Image','IntraImage_Quadrant_Permutation','CrossImage_4Quadrant_Mosaic']):
        def get3(k):return arr(mode,k,GROUPS[:3])
        np.testing.assert_array_equal(get3('phi'),phi[:600])
        e=record(label,get3('est'))
        A3[label]=summary(e,Jtrue=get3('Jtrue'),energy=get3('energy'),rms=get3('rms'))
        A3[label].update(Jtrue=get3('Jtrue').tolist(),energy=get3('energy').tolist(),rms=get3('rms').tolist(),
                         energy_sd=float(get3('energy').std()))
        if mode=='mosaic':A3[label].update(sources=get3('sources').tolist())
    margins=arr('axis','margins')
    assert margins.shape==(1122,4,3) and margins[:,:,0].min()>0
    assert np.abs(arr('axis','baseline')[:,:,0]-base_aux['Jtrue'][:,None]).max()<.001
    choice=geterr(arr('axis','context_choice'),phi[:,:,None])
    curves={}
    for k,name in enumerate(PREFIX):
        curves[name]=curve(margins[:,:,k],{l:abs(z)>=pi/2 for l,z in dict(context_8=choice[:,:,k],
                    coarse_0123=coarse,adam_0123=first,RevisitFlip2=base,single64_Adam=axis).items()})
    slices=raw('slices')
    for sl in slices:
        for key in ('initial','true'):
            assert np.shape(sl[key]['J'])==(65,65)
    assert slices[0]['Delta']>0>slices[1]['Delta']
    A4=dict(curves=curves,identity_max_abs_error=identity,prefix_order=PREFIX,
            signed_m_pi=margins.tolist(),context_8_error_rad=choice.tolist(),J_prefix=arr('axis','baseline').tolist(),
            divergence=checkdiv(),landscapes=slices)
    audit=dict(frame_order=[dict(dataset=n,db=db,n=SIZES[n]) for n,db in GROUPS],
        phi=phi.tolist(),err_rad=E,psnr=dict(base=base_aux['psnr'].tolist(),zm=zm_aux['psnr'].tolist()),
        sign=signs.tolist(),random_prefix_rad=arr('axis','random').tolist(),model_flip_margins=low_margins,
        path=path.tolist(),pool_four_rad=pool.tolist(),pool_four_J=sco.tolist(),
        single_Adam_rad=singlepool[:,:,64:].tolist(),pool_single_J=axscore.tolist(),sym_J_first32=arr('axis','sym_scores').tolist())
    out=dict(schema='phase_ref_r2a_mechanism.v1',protocol=manifest(),A1=rec,A2=A2,A3=A3,A4=A4,audit=audit)
    dumps(OUT,out)
    assert json.loads(OUT.read_text())==json.loads(json.dumps(out))
    log('audited',OUT,OUT.stat().st_size)
if __name__=='__main__':main()
