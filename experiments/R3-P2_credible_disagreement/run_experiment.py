"""R3-P2. Run from this directory with the frozen Python environment."""
import os
import sys
sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import sklearn
import scipy

import analysis_stats as stats
import fit
import inputs
import policy
import theory
import views
from policy import P, METHODS, joint, encode

ROOT = Path(__file__).resolve().parent
LOCK = Path('dev_lock.json')
CODES = (3,5)
VERIFIERS = ('real','oracle')


def digest(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, obj):
    def convert(x):
        if isinstance(x,np.ndarray):
            return x.tolist()
        return x.item()
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=convert,allow_nan=False)+'\n')
    tmp.replace(path)


def load(name):
    with open(f'frozen/{name}.pkl','rb') as f:
        return pickle.load(f)


def freeze_calibration(pred,splits,audit):
    selection = policy.select(pred['balanced'])
    tables = {}
    policies = {}
    for task,bits in pred.items():
        j = joint(bits)
        tables[task] = dict(joint=j,cal_fit=stats.diagnostic(bits))
        for n in CODES:
            temp = policy.temperature(bits,n)
            for v in VERIFIERS:
                policies[task,n,v] = policy.make_policy(j,task,n,selection['c'],v=='oracle',temp)
    fit.freeze('policies',policies)
    save('frozen/splits.json',splits)
    save('frozen/likelihoods.json',tables)
    # Portable full rules and blind marginal values allow independent budget sweeps.
    save('frozen/actions.json',{'|'.join(map(str,k)):v for k,v in policies.items()})
    files = [*Path('frozen').glob('*'), *map(Path,['run_experiment.py','views.py','fit.py',
             'inputs.py','policy.py','analysis_stats.py','theory.py'])]
    lock = dict(selection=selection, seed=42, P=P, route_one=sorted(views.ROUTE),
                input_hashes=audit['files'].copy(), method_order=METHODS,
                joint_index='8Y+4L+2X+V', action_axes='method,(prediction,q),p,L,word',
                versions=[sys.version, sklearn.__version__,np.__version__,scipy.__version__],
                sha256={str(path):digest(path) for path in sorted(files)})
    save(LOCK,lock)
    return lock


def checked_lock():
    lock = json.loads(LOCK.read_text())
    for path,h in lock['sha256'].items():
        if digest(path)!=h:
            raise SystemExit(f'Frozen file changed: {path}')
    if lock['versions']!=[sys.version,sklearn.__version__,np.__version__,scipy.__version__]:
        raise SystemExit('Runtime version mismatch')
    return lock


def confirm_guard(seal):
    if not seal or not LOCK.exists() or not Path('summary.json').exists():
        raise SystemExit('Requires passing dev run and --confirm-seal SHA256(dev_lock.json)')
    summary = json.loads(Path('summary.json').read_text())
    if seal!=digest(LOCK) or summary['lock_sha256']!=seal:
        raise SystemExit('Wrong confirm seal')
    lock = checked_lock()
    if not summary['verdict']['all_pass'] or not all(summary['verdict']['gates'].values()):
        raise SystemExit('Phase 4 gates failed. Confirmation prohibited.')
    Path('confirm').mkdir(exist_ok=False)  # exclusive single-shot reservation before access
    Path('confirm/seal').write_text(seal+'\n')
    return lock


def evaluate_groups(data, audio, confirm):
    rows = data.read(inputs.TEST if confirm else inputs.DEV,5500 if confirm else 3100)
    x,y = views.text_data(rows)
    ids = np.array([r['id'] for r in rows])
    assert len(np.unique(ids))==len(rows)
    bits = views.predict_text(load('text'),x,y)
    assert np.all(np.bincount(bits['balanced'][0])==(2250 if confirm else 1500))
    for task, b in bits.items():
        keys = ids if task=='oos' else ids[y!='oos']
        yield task,[(task,keys,None,b)]
        if task=='masked':
            yield 'masked_fixed',[('balanced',keys,None,b)]
    files, spk, digits, features = audio if audio is not None else data.speech()
    groups = []
    for s in np.unique(spk):
        idx = np.flatnonzero(spk==s)
        name = 'speech_'+('all' if confirm else s)
        groups.append((name,files[idx],spk[idx],
                       views.predict_audio(load(name),features,digits,idx)))
    yield 'speech',groups


def emit(stream, task, ids, clusters, bits, n, v, c, values):
    # Cache repeated strings only. No rounding of unit expectations.
    units = [f'{key},{sp},{y},{l},{x},{z}' for key,sp,(y,l,x,z) in
             zip(ids,clusters if clusters is not None else ['']*len(ids),bits.T)]
    for i,m in enumerate(METHODS):
        for s,p in enumerate(P):
            prefix = f'{task},{n},{p},{v},{m},{c},'
            fmt = {}
            for key, row in zip(units,values[i,s]):
                token = row.tobytes()
                if token not in fmt:
                    fmt[token] = ','.join(map(str,row.tolist()))
                stream.write(prefix+key+','+fmt[token]+'\n')


def run(data,lock,audio,confirm):
    out = Path('confirm') if confirm else Path('.')
    selection = lock['selection']
    c = selection['c']
    tables = json.loads(Path('frozen/likelihoods.json').read_text())
    policies = load('policies')
    sanity = dict(theory=theory.audit(),cal_fit=tables, evaluation={},
                  tost_check=[stats.tost(np.full(100,d)) for d in (0.,.006,-.006)])
    assert [a['passed'] for a in sanity['tost_check']]==[True,False,False]
    results = {}
    with (out/'per_unit_results.csv').open('w',buffering=1<<20) as stream:
        stream.write('task,code_len,p,verifier_type,method,c,unit_id,speaker,y,l,x,v,verify,error,risk\n')
        for task,groups in evaluate_groups(data,audio,confirm):
            print('Evaluating', task, flush=True)
            ids = np.concatenate([g[1] for g in groups])
            clusters = np.concatenate([g[2] for g in groups]) if task=='speech' else None
            bits = np.hstack([g[3] for g in groups])
            sanity['evaluation'][task] = stats.diagnostic(bits)
            results[task] = {}
            for k,n in enumerate(CODES):
                results[task][str(n)] = {}
                for v in VERIFIERS:
                    chunks = []
                    for name,_,_,b in groups:
                        pol = policies[name,n,v]
                        scores = policy.integrate(pol,task,n,c,v=='oracle')
                        chunks.append(scores[:,:,encode(b)])
                    values = np.concatenate(chunks,axis=2)
                    assert np.all((values[:,:,:,:2]>=-1e-12)&(values[:,:,:,:2]<=1+1e-12))
                    emit(stream,task,ids,clusters,bits,n,v,c,values)
                    results[task][str(n)][v] = stats.summarize(
                        values,clusters,selection['star'],selection['peak_indices'][k])
    sanity['access'] = data.audit
    sanity['zero_holdout_dev'] = None if confirm else (
        not data.audit['denied'] and data.audit['wav_count']==2000 and
        set(data.audit['files'])=={f.name for f in (inputs.TRAIN,inputs.MAN,inputs.DEV)})
    if not confirm:
        assert sanity['zero_holdout_dev']
    verdict = stats.gates(sanity['theory'],results['balanced'])
    save(out/'sanity_check.json',sanity)
    summary = dict(mode='confirm' if confirm else 'dev',lock_sha256=digest(LOCK),
                   csv_sha256=digest(out/'per_unit_results.csv'),selection=selection,
                   states=P,metrics=['verify','error','risk'],bootstrap=stats.B,
                   verdict=verdict,results=results)
    save(out/'summary.json',summary)
    print(verdict,flush=True)
    from report import write
    write(out)


def main():
    if Path.cwd()!=ROOT or not __debug__:
        raise SystemExit('Run from the experiment directory without -O')
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--mode',choices=['dev','confirm'],required=True)
    parser.add_argument('--confirm-seal')
    parser.add_argument('--reuse-lock',action='store_true')
    args = parser.parse_args()
    confirm = args.mode=='confirm'
    audio = None
    if confirm:
        if args.reuse_lock:
            parser.error('Confirmation always uses the original lock')
        lock = confirm_guard(args.confirm_seal)
        data = inputs.Inputs(True)
    else:
        if args.confirm_seal is not None or Path('confirm').exists():
            parser.error('Dev does not accept a seal or follow confirmation')
        data = inputs.Inputs()
        if args.reuse_lock:
            lock = checked_lock()
            data.read(inputs.TRAIN,15095)
            audio = data.speech()
            if data.audit['files']!=lock['input_hashes']:
                raise SystemExit('Training data changed')
        else:
            if LOCK.exists():
                parser.error('Existing lock. Use --reuse-lock to reproduce without refitting.')
            Path('frozen').mkdir(exist_ok=True)
            pred,splits,audio = fit.fit(data)
            fit.freeze('calibration',(pred,splits,data.audit))
            lock = freeze_calibration(pred,splits,data.audit)
    run(data,lock,audio,confirm)


if __name__=='__main__':
    main()
