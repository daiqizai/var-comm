"""Run preflight, locked development, or a separately authorized confirmation."""
import argparse
import gzip
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from protocol import (DEV, CK, REF, SEED, DIRECT, WIENER, GEN, G2, PROJ, LEGACY,
                      TAUS, KAPPAS, digest, save, check_path, json, np, restore,
                      source, gpu, matched, measure)
import deployment

HERE = Path(__file__).resolve().parent


def parse():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for k in ['manifest','svhn_train_mat','mnist_dir','ckpt_dir','out',
              'holdout_manifest','frozen_lock']:
        parser.add_argument('--'+k, required=k not in ('manifest','holdout_manifest','frozen_lock'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--allow_holdout_confirm', action='store_true')
    a = parser.parse_args()
    confirm = a.allow_holdout_confirm
    if confirm:
        if a.manifest or not (a.holdout_manifest and a.frozen_lock):
            parser.error('Separate confirmation needs holdout manifest and frozen lock only')
    elif a.holdout_manifest or a.frozen_lock or not a.manifest:
        parser.error('Development accepts only the certified development manifest')
    for key,value in vars(a).items():
        if isinstance(value,str):
            setattr(a,key,check_path(value,confirm and key=='holdout_manifest'))
    if a.out.name != 'R004_exp1':
        parser.error('Expected R004_exp1 output directory')
    for f in [a.ckpt_dir/'backbone.pt', *[a.mnist_dir/('t10k-'+t+'-ubyte.gz')
                                            for t in ('images-idx3','labels-idx1')]]:
        check_path(f)
    return a


def load_data(args, manifest, split, state):
    from backbone import load_rows
    from torch.nn.functional import interpolate
    def read(tag, offset):
        with gzip.open(args.mnist_dir/('t10k-'+tag+'-ubyte.gz')) as stream:
            return np.frombuffer(stream.read(),np.uint8,offset=offset)
    import hashlib
    for domain,key in enumerate(['svhn_new','mnist_ood']):
        if split in ('cal','eval'):
            rows = manifest[key+'_dev_'+split]
            expected = 90 if split=='cal' else 180
            assert (np.bincount([r['digit'] for r in rows],minlength=10)==expected).all()
        else:
            candidates = [v for k,v in manifest.items() if k.startswith(key+'_') and
                          ('holdout' in k or 'confirm' in k) and isinstance(v,list)]
            if len(candidates)!=1:
                raise ValueError('Expected one confirmation set per domain')
            rows = candidates[0]
        if domain==0:
            assert set(state['train_hashes']).isdisjoint(r['rgb_sha256'] for r in rows)
            images,_ = load_rows(args.svhn_train_mat,rows)
        else:
            idx = np.array([r['mnist_index'] for r in rows])
            gray = read('images-idx3',16).reshape(-1,28,28)[idx]
            assert idx.min() >= 0 and len(np.unique(idx))==len(rows)
            assert read('labels-idx1',8)[idx].tolist()==[r['digit'] for r in rows]
            assert [hashlib.sha256(x).hexdigest() for x in gray]==[r['gray28_sha256'] for r in rows]
            images = interpolate(gpu(gray[:,None])/255, size=(32,32), mode='bilinear',
                                 align_corners=False).repeat(1,3,1,1)
        yield domain,rows,images


def tune(nets,src,d,par):
    high = (d['S']==3.6)&(d['L']==2)&(d['X']==1)
    def utility(arr):
        return float((arr[high,0]>=0).mean()-arr[:,1].mean())
    grid = {}
    for sphere in (False,True):
        for kappa in KAPPAS:
            name = f'w{int(sphere)}_{kappa}'
            d[name] = measure(nets,src,d,WIENER,dict(par,sphere=sphere,kappa=kappa))
            grid[name] = utility(d[name])
    win = max(grid,key=grid.get)
    par.update(wiener_cal=grid,sphere=win[1]=='1',kappa=float(win[3:]))
    d[WIENER] = d[win]
    grid = {}
    for tau in TAUS:
        name = f'p{tau}'
        d[name] = measure(nets,src,d,PROJ,dict(par,tau=tau))
        grid[name] = utility(d[name])
    win = max(grid,key=grid.get)
    par.update(projection_cal=grid,tau=float(win[1:]))
    d[PROJ] = d[win]


def select(d,par):
    hi = (d['S']==3.6)&(d['L']==2)&(d['X']==1)
    f0,f2 = [d[k][:,1].mean() for k in (DIRECT,G2)]
    scores = {}
    for k in GEN:
        if k == G2:
            continue
        f = d[k][:,1].mean()
        rho = np.clip((f0-f)/(f0-f2),0,1) if f0>f2 else 0.
        scores[k] = float((d[k][hi,0]>=0).mean()+.25*rho-f)
    par.update(rescue_cal=scores,best=max(scores,key=scores.get))


def sources(nets,args,manifest,split,state,out):
    from report import health
    sources = {}
    for domain,rows,images in load_data(args,manifest,split,state):
        for inv in range(1+int(split=='cal' and domain==1)):
            src = source(nets,rows,images,args.preflight,inv)
            tag = split+f'_D{domain}'+('_inverted' if inv else '')
            print(tag, health(src), flush=True)
            np.savez(out/(tag+'.npz'),**{k:v for k,v in src.items() if k!='features'})
            if not inv:
                sources[domain] = src
    return sources


def experiment(nets,sets,split,params,out):
    fit = split=='cal'
    for domain,src in sets.items():
        for c in range(2):
            key = f'D{domain}_C{c}'
            tag = split+'_'+key
            seed = SEED + {'cal':100,'eval':200,'confirm':300}[split] + 10*domain+c
            d = matched(src,c,seed)
            if fit:
                params[key] = dict(cov=np.cov(src['z'].T))
            par = params[key]
            if fit:
                tune(nets,src,d,par)
            for arm in [DIRECT,WIENER,*GEN]+([] if c else [LEGACY]):
                if arm not in d:
                    d[arm] = measure(nets,src,d,arm,par)
                print(tag,arm,len(d['S']),round(time.monotonic()-START,1),flush=True)
            if fit:
                select(d,par)
            np.savez(out/(tag+'.npz'),**d)
            if domain==0:
                if fit:
                    par['pca'] = deployment.fit_pca(src['z'])
                frames = deployment.run(nets,src,c,seed+500,par,fit)
                np.savez(out/(tag+'_frames.npz'),**frames)


def main():
    a = parse()
    confirm = a.allow_holdout_confirm
    mode = 'confirm' if confirm else ('preflight' if a.preflight else 'dev')
    out = check_path(a.out/mode)
    out.mkdir(exist_ok=True,parents=True)
    code = {k:digest(HERE/k) for k in ['run_exp1.py','protocol.py','deployment.py','report.py']}
    if confirm:
        summary = json.loads((HERE/'dev_summary.json').read_text())
        if digest(a.frozen_lock)!=summary['lock_sha256']:
            raise ValueError('Unrecognized lock')
        lock = json.loads(a.frozen_lock.read_text())
        if lock['code']!=code or lock['mode']!='dev' or lock['checkpoint']!=CK:
            raise ValueError('Frozen program mismatch')
        params = lock['params']
        with (out/'started').open('x') as f:
            f.write('one-shot confirmation\n')
        manifest = json.loads(a.holdout_manifest.read_text())
        lockfile = a.frozen_lock
    else:
        if digest(a.manifest)!=DEV:
            raise ValueError('Uncertified input')
        manifest = json.loads(a.manifest.read_text())
        for name,field in [('svhn_new','rgb_sha256'),('mnist_ood','gray28_sha256')]:
            hashes = [r[field] for part in ['cal','eval'] for r in manifest[name+'_dev_'+part]]
            assert len(set(hashes))==len(hashes)==2700
        params = {}
        lockfile = out/'calibration_lock.json'
    nets,state = restore(a.ckpt_dir)
    import torch
    from report import build
    with torch.inference_mode():
        if not confirm:
            cal = sources(nets,a,manifest,'cal',state,out)
            experiment(nets,cal,'cal',params,out)
            save(lockfile,dict(mode=mode,manifest=DEV,checkpoint=CK,receiver=REF,
                               code=code,params=params))
            params = json.loads(lockfile.read_text())['params']
        split = 'confirm' if confirm else 'eval'
        sets = sources(nets,a,manifest,split,state,out)
        experiment(nets,sets,split,params,out)
    assert digest(a.ckpt_dir/'backbone.pt')==CK
    result = build(out,mode,lockfile)
    save(out/(mode+'_summary.json'),result)
    if mode=='dev':
        save(HERE/'dev_summary.json',result)
    print(mode,'complete',time.monotonic()-START,flush=True)


if __name__=='__main__':
    START = time.monotonic()
    main()
