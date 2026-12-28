"""R011-EXP2 development-only run. See README.md for estimands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

import dataset
from grids import FAMILIES, NESTED, SYMMETRIC, UNILATERAL, designs
from inference import B, CONTROL, SEED, resampler, summarize
from receivers import ALPHAS, METRICS, RX, evaluate, fit, transmit
from theory import certificate
from wire import check_wire, decode

OUT = Path(__file__).resolve().parent/'results'
JOBS = [(offset,family) for offset in ('raw','centered') for family in FAMILIES]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def plain(obj):
    if isinstance(obj,np.ndarray):
        return plain(obj.tolist())
    if isinstance(obj,dict):
        return {k:plain(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):
        return [plain(v) for v in obj]
    if isinstance(obj,np.generic):
        return plain(obj.item())
    if isinstance(obj,float) and not np.isfinite(obj):
        return None
    return obj


def save(name,obj):
    def encode(value):
        return json.dumps(plain(value),allow_nan=False,separators=(',',':'))
    raw = (''.join(encode(x)+'\n' for x in obj) if name.endswith('.jsonl')
           else encode(obj)+'\n').encode()
    assert len(raw)<1_500_000, (name,len(raw))
    (OUT/name).write_bytes(raw)
    return digest(raw)


def selftest():
    if not __debug__:
        raise RuntimeError('must enable assertions')
    check_wire()
    # A complete public decode with arbitrary frozen predictions and no targets.
    g = dict(first=[-.3,.3],second=[-.5,0,.5],mode=4)
    x = np.linspace(-1,1,80)
    y = x[::-1]
    a,b = transmit(x,y,g)
    cells = np.arange(12*13*13)//169
    model = dict(mode=4,predictions=cells)
    expected = np.searchsorted(g['first'],x,'right')*4+np.searchsorted(g['second'],y,'right')
    assert np.array_equal(decode(a,b,model),expected)
    assert np.array_equal(decode(a[:16],b[:18],model),expected[:40])
    return certificate()


def train_job(job):
    offset,family = job
    shift = PARAMS['offsets_mv'][offset]
    tr,cal = [dataset.prepare(s,PARAMS,shift) for s in (TRAIN,CAL)]
    grids = designs(*tr[:3],tr[3][:,0],PARAMS['span_mv'],family)
    models,meta = {},{}
    for key,g in grids.items():
        models[key],meta[key] = fit(tr,cal,g)
    print('Fit complete',job,flush=True)
    return models,meta


def evaluation_job(job):
    offset,family = job
    models,meta = FITTED[job]
    ev = dataset.prepare(EVAL,PARAMS,PARAMS['offsets_mv'][offset])
    metrics = {}
    for key,model in models.items():
        g = meta[key]['grid']
        assert digest(model['predictions'].astype('<f8').tobytes())==meta[key]['receiver_sha256']
        metrics[key] = evaluate(ev,g,model)
        if key in (SYMMETRIC.format(family),UNILATERAL.format(family),NESTED):
            metrics[CONTROL+key] = evaluate(ev,g,model,True)
    print('Evaluated',job,flush=True)
    return metrics


def parallel(fn):
    with ProcessPoolExecutor(max_workers=len(JOBS),mp_context=mp.get_context('fork')) as pool:
        return dict(zip(JOBS,pool.map(fn,JOBS)))


def main(root):
    global TRAIN,CAL,PARAMS,FITTED,EVAL
    theory = selftest()
    OUT.mkdir(exist_ok=True)
    theory_hash = save('theory_certificate.json',theory)
    m,manifest_sha = dataset.manifest(root)
    TRAIN = dataset.read_split(root,m,'dev_train')
    PARAMS = dataset.lock(TRAIN)
    CAL = dataset.read_split(root,m,'dev_cal')
    FITTED = parallel(train_job)
    files = {p.name:digest(p.read_bytes()) for p in OUT.parent.glob('*.py')}
    frozen = dict(sha256_sources=files,sha256_dev_manifest=manifest_sha,
                  params=PARAMS,thresholds_mv=PARAMS['thresholds_adc']/2000,
                  prevalence_train=dataset.prepare(TRAIN,PARAMS,0)[3].mean((0,2)),
                  alpha_grid=ALPHAS,models={'_'.join(k):v[1] for k,v in FITTED.items()})
    frozen_hash = save('frozen_params_sha256.json',frozen)
    print('Locked before dev_eval',frozen_hash,flush=True)
    EVAL = dataset.read_split(root,m,'dev_eval')
    results = parallel(evaluation_job)
    weights = resampler()
    x,y,d,lead3 = EVAL
    labels = dataset.prepare(EVAL,PARAMS,0)[3]
    shifted = np.roll(y,500,axis=1)
    direct = np.stack([((d/2000.)**2).mean(1),((shifted-x)**2).mean(1),
                       ((shifted-y)**2).mean(1)],axis=1)
    summary = dict(experiment='R011-EXP2',dataset='DS-042', verified_dat=190,
                   split_n=[60,30,100], n_samples_each=32000, per_patient_frames=800,
                   bootstrap=dict(seed=SEED,replicates=B,unit='patient',bounds='one-sided'),
                   sha256_frozen=frozen_hash,sha256_theory=theory_hash,
                   lead_III_rmse_mv={s:float(a[3].mean()) for s,a in
                                     zip(dataset.SPLITS,[TRAIN,CAL,EVAL])},
                   lead_III_dev_eval=dict(median_mv=np.median(lead3),max_mv=lead3.max(),
                                          above_0_002_mv=int((lead3>.002).sum())),
                   direct_control_mean_mv2=dict(zip(['aligned_power','shifted_power',
                                                     'shifted_error_vs_aligned'],direct.mean(0))),
                   thresholds_mv=PARAMS['thresholds_adc']/2000,
                   all_positive_patients=labels.all(2).sum(0),
                   all_negative_patients=(~labels).all(2).sum(0),
                   eligible_ber=((labels.any(2))&(~labels).any(2)).sum(0),
                   eligible_small=(~labels).any(2).sum(0),metric_order=METRICS,
                   receiver_order=RX, experiments={},
                   primary_rule='All four gates for both strong receivers on raw Uniform '
                                'and raw LloydMax at q50. All other analyses are audits.',
                   missing_policy='Undefined within-patient ratios remain null. Resample '
                                  '100 patients, average valid pairs for each endpoint.')
    for job,data in results.items():
        name = '_'.join(job)
        group,stats = summarize(data,job[1],weights)
        group['stats_sha256'] = save('bootstrap_'+name+'.json',stats)
        rows = [dict(patient_id=r['patient_id'], lead_III_rmse_mv=lead3[p],
                     positive_n=labels[p].sum(1),direct_mv2=direct[p],
                     metrics={key:values[p] for key,values in data.items()})
                for p,r in enumerate(m['dev_eval'])]
        suffix = '' if job==JOBS[0] else '_'+name
        group['entities_file'] = 'per_entity_dev_eval'+suffix+'.jsonl'
        group['entities_sha256'] = save(group['entities_file'],rows)
        summary['experiments'][name] = group
    primary = [summary['experiments']['raw_'+f]['gate_tests']['q50']
               for f in ('Uniform','LloydMax')]
    summary['both_strong_receivers_pass'] = {f:all(x['all_pass'] for x in g.values())
                                             for f,g in zip(FAMILIES,primary)}
    summary['unlock_holdout_recommended'] = all(summary['both_strong_receivers_pass'].values())
    save('dev_summary.json',summary)
    print('unlock_holdout_recommended',summary['unlock_holdout_recommended'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-root',type=Path,default=os.environ.get('R011_LOCAL_ROOT'))
    args = parser.parse_args()
    if args.local_root is None:
        parser.error('supply --local-root or R011_LOCAL_ROOT')
    main(args.local_root)
