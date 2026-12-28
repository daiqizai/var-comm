"""R011-EXP1 development-only runner."""
import argparse
from hashlib import sha256
from fractions import Fraction
import json
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'

import numpy as np
import scipy
import sklearn

from geometry import load_split, train_model, choose_classifier
from wire import KLT, MODES, M, selftest, decode
from theory import certificate, MASKS
from evaluate import evaluate, calibrate
from analysis_exp1 import analyze

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def json_value(v):
    if isinstance(v, Fraction):
        return str(v)
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))


def write(name,data):
    content=json.dumps(data,indent=2,default=json_value,allow_nan=False)+'\n'
    assert len(content.encode())<1_500_000
    (OUT/name).write_text(content)


def freeze(f,cache,lock,selection,manifest):
    params=cache/'frozen_params.npz'
    config=dict(lock=lock,classifier=selection['selected'],modes=MODES,klt=KLT,
                quantizer_sigma=3.5,logistic_alpha=10,rbf_gamma=1/112,rbf_alpha=.05,
                rbf_score_scale=10,classes=manifest['classes'])
    np.savez(params,**f,config=np.array(json.dumps(config,sort_keys=True)))
    with np.load(params,allow_pickle=False) as archive:
        restored={k:archive[k] for k in archive.files}
    entries={k:dict(shape=v.shape,dtype=str(v.dtype),nbytes=v.nbytes,
                    sha256=sha256(v.tobytes()).hexdigest()) for k,v in restored.items()}
    restored.pop('config')
    assert all(np.array_equal(restored[k],v) for k,v in f.items())
    for v in restored.values():
        v.flags.writeable=False
    write('frozen_params_sha256.json',dict(filename=params.name,sha256=digest(params),
          size_bytes=params.stat().st_size,arrays=entries,configuration=config,
          source_sha256={p.name:digest(p) for p in sorted(HERE.iterdir()) if p.suffix in ('.py','.cpp')}))
    return restored


def save_rows(ids,r,loss,deltas):
    directory=OUT/'masks'
    directory.mkdir(exist_ok=True)
    def rows(path,records):
        size=0
        with path.open('w') as stream:
            for record in records:
                line=json.dumps(record,separators=(',',':'),allow_nan=False)+'\n'
                size+=len(line.encode())
                assert size<1_500_000
                stream.write(line)
    for name,values in loss.items():
        rows(directory/(name+'.jsonl'),
             (dict(cad_family_id=i,loss=v.tolist()) for i,v in zip(ids,values)))
    # The full precision per-mask arrays above are the authoritative inputs.
    rows(OUT/'per_entity_dev_eval.jsonl',
         (dict(cad_family_id=ident,
               expected=np.round(np.stack([v[j] for v in r.values()]),7).tolist(),
               gain=float(deltas['gain'][0][j]),billed_gain=float(deltas['billed_gain'][0][j]),
               chamfer_gain=float(deltas['gain_Chamfer'][0][j]))
          for j,ident in enumerate(ids)))


def main(root):
    assert __debug__ and sys.dont_write_bytecode
    cache=root/'tmp/r011_exp1_cache'
    cache.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(exist_ok=True)
    selftest()
    print('Preflight selftest passed',flush=True)
    write('theory_certificate.json',certificate(cache))
    path=root/'splits/R011/dev_only/exp1_dev_manifest.json'
    manifest=json.loads(path.read_text())
    assert manifest['experiment']=='R011-EXP1' and len(manifest['classes'])==10
    train=load_split(root,manifest,'dev_train',cache)
    cal=load_split(root,manifest,'dev_cal',cache)
    assert len(train[2])==600 and len(cal[2])==200
    f=train_model(train[1],train[2])
    selection=choose_classifier(cal[1],cal[2],f)
    selftest(f)
    cal_loss=evaluate(cal,f)
    lock=calibrate(cal_loss)
    f=freeze(f,cache,lock,selection,manifest)
    print('Locked on calibration:',lock['primary'],lock['Best_Fixed_DevCal'],lock['Best_Fixed_320B'],flush=True)
    groups=['dev_train','dev_cal','dev_eval']
    ids=[x['cad_family_id'] for x in manifest['dev_eval']]
    assert len(ids)==300
    for field in ('cad_family_id','raw_sha256','geom_fingerprint'):
        assert len({x[field] for split in groups for x in manifest[split]})==1100
    ev=load_split(root,manifest,'dev_eval',cache)
    losses=evaluate(ev,f,lock)
    report,r,deltas=analyze(losses,lock)
    report.update(experiment='R011-EXP1',dataset='DS-041',manifest_sha256=digest(path),
                  frozen_sha256=digest(cache/'frozen_params.npz'),mask_order=MASKS,
                  per_entity_expected_order=list(r),selftest='passed',
                  classes=manifest['classes'],class_counts={s:np.bincount(d[2]).tolist()
                      for s,d in zip(groups,(train,cal,ev))},
                  classifier=selection,clean64_accuracy=dict(
                      dev_cal=1-float(cal_loss[M][:,7,0].mean()),
                      dev_eval=1-float(losses[M][:,7,0].mean())),
                  versions=dict(python=sys.version.split()[0],numpy=np.__version__,
                                scipy=scipy.__version__,sklearn=sklearn.__version__))
    assert all(type(v) is bool for v in report['gates'].values())
    save_rows(ids,r,losses,deltas)
    write('dev_summary.json',report)
    print('Accuracy',report['clean64_accuracy'],'gates',report['gates'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--local-root',type=Path,default=os.environ.get('R011_LOCAL_ROOT'))
    args=parser.parse_args()
    if args.local_root is None:
        parser.error('Specify --local-root or R011_LOCAL_ROOT')
    main(args.local_root.resolve())
