#!/usr/bin/env python3
"""R3-P1 CPU experiment. Run with the registered interpreter from this directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
DATA = Path('$SEMCOM_CACHE_DIR/external_datasets')
PYTHON = '$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python'
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TMPDIR=str(ROOT))
TRAIN = DATA/'clinc150/clinc150_train_clean.json'
TEXT_DEV = DATA/'clinc150/clinc150_dev_val_clean.json'
AUDIO_DEV = DATA/'fsdd/fsdd_dev_4spk_manifest.json'
TEXT_CONFIRM = DATA/'clinc150/clinc150_confirm_test_clean.json'
AUDIO_CONFIRM = DATA/'fsdd/fsdd_holdout_2spk_manifest.json'
WAV = DATA/'fsdd/free-spoken-digit-dataset-master/recordings'
FROZEN = ROOT/'frozen'
LOCK = ROOT/'dev_lock.json'
SOURCES = ['run_experiment.py','views.py','estimators.py','theory.py','report.py','protocol.json']


class Access:
    def __init__(self,dev):
        self.dev = dev
        self.allowed = {TRAIN,TEXT_DEV,AUDIO_DEV} if dev else {TEXT_CONFIRM,AUDIO_CONFIRM}
        self.opens = []
        self.holdout = 0

    def register(self,path):
        if path.parent!=WAV or path.resolve()!=path:
            raise PermissionError(path)
        self.allowed.add(path)

    def audit(self,event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        if args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
            if not path.resolve().is_relative_to(ROOT) and path!=Path(os.devnull):
                raise PermissionError(f'write outside experiment: {path}')
        if path.is_relative_to(DATA) or path.suffix.lower()=='.wav' or path.name in {
                f.name for f in (TRAIN,TEXT_DEV,AUDIO_DEV,TEXT_CONFIRM,AUDIO_CONFIRM)}:
            sealed = path in (TEXT_CONFIRM,AUDIO_CONFIRM) or any(
                x in path.name for x in ('_theo_', '_yweweler_', 'confirm_test','holdout_2spk'))
            if (self.dev and sealed) or path not in self.allowed or path.resolve()!=path:
                raise PermissionError(f'dataset open denied: {path}')
            self.holdout += int(sealed)
            self.opens.append(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda z:z.item())+'\n')


def authorize(args):
    if not args.confirm_seal or not LOCK.is_file() or args.confirm_seal!=digest(LOCK):
        raise SystemExit('Confirmation denied: explicit --confirm-seal with matching dev_lock SHA-256 required.')
    lock = json.loads(LOCK.read_text())
    if not lock['eligible'] or not all(lock['gates'].values()):
        raise SystemExit('Confirmation denied: dev gates failed.')
    for name,sha in lock['artifacts'].items():
        path = ROOT/name
        if not path.resolve().is_relative_to(ROOT) or digest(path)!=sha:
            raise SystemExit('Confirmation denied: frozen artifact mismatch.')
    if versions()!=lock['versions']:
        raise SystemExit('Confirmation denied: runtime mismatch.')
    marker = ROOT/'confirmation.started'
    with marker.open('x') as f:
        f.write(args.confirm_seal+'\n')
        f.flush()
        os.fsync(f.fileno())


import numpy as np
import pandas as pd
import scipy
import sklearn
import joblib
from estimators import (METRICS, CHANNELS, DIFS, REPS, counts, empirical, marginal_error,
                        integrate, bootstrap, resample_weights, cluster_boot, summarize, intervals)
from theory import witness
from views import text_views,speech_views,acoustic,DEV_SPEAKERS
from report import gates,write_report


def versions():
    return dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                pandas=pd.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__)


def parity(theory):
    s,t,y = np.array([list(map(int,z)) for z in theory['states']]).T
    fit = counts(y,s,t,2)
    arr = next(integrate(fit[None],[.75],True))[0,0,y,s,t].mean(axis=0)
    ref = np.array(list(theory['scores'].values()))[:,[0,2,1,3]]
    return float(abs(arr-ref).max())


def evaluate(dataset,rows,stream,config,out,dev,summary,speakers,tables,audit):
    ps = config['p']
    text = dataset=='CLINC150'
    ids = np.array([r['id' if text else 'file'] for r in rows])
    assert len(set(ids))==len(rows)
    who = np.array([r.get('speaker','') for r in rows])
    if text:
        weights = resample_weights(config['seed'],len(rows))
    first = text
    groups = {(k,p):([],[]) for k in config['bins'] for p in ps}
    for target,view,k,y,s,t,fold,fit in stream:
        nf = len(fit)
        if dev:
            assert set(fold)==set(range(nf)) and nf==(5 if text else 4)
            for f in range(nf):
                mask = fold!=f
                assert fit[f].sum()==mask.sum() and not np.intersect1d(ids[mask],ids[~mask]).size
                if text:
                    assert np.array_equal(counts(y[mask],s[mask],t[mask],k)[0],fit[f])
                else:
                    assert not set(who[mask]) & set(who[~mask])
                audit['verified_fold_tables'] += 1
        joint = counts(y,s,t,k)[0]
        for f,table in enumerate(fit):
            audit['max_marginal_error'] = max(audit['max_marginal_error'],marginal_error(table),
                                              marginal_error(joint))
            for yy,ss,tt in np.ndindex(table.shape):
                tables.append([dataset,target,view,k,f,yy,ss,tt,table[yy,ss,tt]])
        if text:
            draws = bootstrap(y,s,t,fold,k,ps,weights,None if dev else fit)
        for i,(p,arr) in enumerate(zip(ps,integrate(fit[None],ps,True))):
            info = dict(dataset=dataset,target=target,view=view,bins=k,p=p)
            values = arr[0,fold,y,s,t]
            assert np.isfinite(values).all()
            law,u,v = empirical(joint,p)
            result = dict(**info,n=len(y),**law,**summarize(values))
            result['u'] = json.dumps(u.tolist())
            result['v'] = json.dumps(v.tolist())
            result['law_positive'] = all(result['law_'+key]>0 for key in DIFS[:3])
            if not text:
                per_speaker = []
                for sp in sorted(set(who)):
                    mask = who==sp
                    per_speaker.append(dict(**info,speaker=sp,n=mask.sum(),prevalence=y[mask].mean(),
                                            **summarize(values[mask])))
                speakers.extend(per_speaker)
                samples = cluster_boot(per_speaker)
            else:
                samples = draws[:,i]
            group,reps = groups[k,p]
            group.append(result)
            reps.append(samples)
            data = pd.DataFrame(dict(**info,unit_id=ids,speaker=who,fold=fold,Y=y,S=s,T=t,
                                     u=u[s],v=v[t]))
            for j,chan in enumerate(CHANNELS):
                for l,m in enumerate(METRICS):
                    data[chan+'_'+m] = values[:,j,l]
            data.to_csv(out/'per_unit_results.csv',mode='w' if first else 'a',header=first,index=False)
            first = False
            audit['unit_rows'] += len(data)
        if k==4:
            print(dataset,target,view,'complete',flush=True)
    for group,reps in groups.values():
        assert len(group)==(36 if text else 4)
        intervals(group,np.stack(reps),text)
        summary.extend(group)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--mode',choices=['dev','confirm'],required=True)
    parser.add_argument('--confirm-seal')
    args = parser.parse_args()
    if not __debug__ or Path.cwd()!=ROOT or sys.executable!=PYTHON:
        parser.error('Use the registered Python without -O in the experiment directory.')
    dev = args.mode=='dev'
    access = Access(dev)
    sys.addaudithook(access.audit)
    if dev:
        if args.confirm_seal or (ROOT/'confirmation.started').exists() or LOCK.exists():
            parser.error('Dev requires an unsealed output directory and no confirmation arguments.')
        FROZEN.mkdir(exist_ok=True)
        out = ROOT
    else:
        authorize(args)
        out = ROOT/'confirmation'
        out.mkdir()
    config = json.loads((ROOT/'protocol.json').read_text())
    theory,curve = witness()
    parity_err = parity(theory)
    assert parity_err<1e-12
    pd.DataFrame(curve).to_csv(out/'provenance_curve.csv',index=False)
    audit = dict(mode=args.mode,exact_theory=theory,integrator_witness_max_error=parity_err,
                 verified_fold_tables=0,max_marginal_error=0.,unit_rows=0)
    inputs = {}
    def read(path):
        raw = path.read_bytes()
        inputs[path.name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    train = read(TRAIN) if dev else None
    text = read(TEXT_DEV if dev else TEXT_CONFIRM)
    audio = read(AUDIO_DEV if dev else AUDIO_CONFIRM)
    results,speakers,tables = [],[],[]
    stream = text_views(train,text,config['seed'],config['bins'],FROZEN)
    evaluate('CLINC150',text,stream,config,out,dev,results,speakers,tables,audit)
    allowed = DEV_SPEAKERS if dev else ('theo','yweweler')
    features = acoustic(audio,WAV,allowed,access.register)
    stream = speech_views(audio,features,config['bins'],FROZEN,dev)
    evaluate('FSDD',audio,stream,config,out,dev,results,speakers,tables,audit)
    assert set(access.opens)==access.allowed and len(access.opens)==len(access.allowed)
    assert audit['max_marginal_error']<1e-12 and (not dev or access.holdout==0)
    assert audit['unit_rows']==6*(36*len(text)+4*len(audio))
    assert len(results)==240 and (not dev or audit['verified_fold_tables']==392)
    audit.update(dataset_opens=len(access.opens),holdout_opens=access.holdout,
                 input_sha256=inputs,verified_wavs=len(audio),speakers=allowed,
                 crossfit_integrity='PASS' if dev else 'FROZEN_DEV_ONLY',
                 marginal_scope='empirical and fitted laws on (Y,S,T), not equality between folds',
                 marginal_preservation='PASS',theory_parity='PASS',cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])
    save(out/'sanity_check.json',audit)
    pd.DataFrame(results).to_csv(out/'family_summary.csv',index=False)
    pd.DataFrame(speakers).to_csv(out/'speaker_summary.csv',index=False)
    pd.DataFrame(tables,columns=['dataset','target','view','bins','fold','Y','S','T','count']).to_csv(
        out/'decoder_tables.csv',index=False)
    summary = gates(results,config)
    summary.update(mode=args.mode,inputs=inputs,versions=versions(),theory=theory,
                   holdout_opens=access.holdout,seed=config['seed'],bootstrap_resamples=REPS,
                   n_text=len(text),n_audio=len(audio),confirmation='NOT_RUN' if dev else 'EXECUTED')
    save(out/'summary.json',summary)
    write_report(out,summary,results,speakers,audit,PYTHON)
    if dev:
        files = [ROOT/z for z in SOURCES]+sorted(FROZEN.iterdir())+[
            ROOT/name for name in ['sanity_check.json','per_unit_results.csv','family_summary.csv',
                                   'summary.json','REPORT.md','decoder_tables.csv',
                                   'speaker_summary.csv','provenance_curve.csv']]
        lock = dict(gates=summary['gates'],eligible=all(summary['gates'].values()),
                    versions=versions(),input_sha256=inputs,config=config,
                    artifacts={str(z.relative_to(ROOT)):digest(z) for z in files})
        with LOCK.open('x') as file:
            json.dump(lock,file,indent=2)
            file.write('\n')
    print(summary['gates'])


if __name__=='__main__':
    main()
