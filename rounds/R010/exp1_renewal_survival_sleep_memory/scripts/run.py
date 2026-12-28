"""Run from the experiment directory with python3 -B scripts/run.py."""
import os
import sys

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
            'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True

import argparse
import json
import platform
import numpy as np
import scipy
import sklearn

from edf_features import load
from experiment import prepare
from evaluate import evaluate
from selftest import OUT, write_json, source_hash, reload_model, gates, alignment, verify_processes


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--replay', action='store_true', help='Verify frozen artifacts and rescore')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    start = source_hash()
    data, manifest = load(args.workers)
    print('Verified 48 manifest pairs.', flush=True)
    if args.replay:
        summary = json.loads((OUT/'dev_summary.json').read_text())
        assert summary['source'] == start and summary['manifest_sha256'] == manifest
        assert alignment(data) == summary['counts']
        b = reload_model()
        verify_processes(summary['frozen_sha256'])
        assert gates(b, data['dev_cal'][0]) == summary['selftest']['frozen']
    else:
        b, summary = prepare(data, args.workers, manifest)
    print('Gates passed. Locked', summary['frozen_sha256'], flush=True)
    summary['runtime'] = dict(python=platform.python_version(), numpy=np.__version__,
                              scipy=scipy.__version__, sklearn=sklearn.__version__, GPU='NOT_RUN')
    evaluate(data['dev_eval'], b, summary, args.workers)
    assert source_hash() == start == summary['source']
    write_json('dev_summary.json', summary)
    print(summary['status'], summary['gates'], 'unlock_holdout', summary['unlock_holdout'])


if __name__ == '__main__':
    main()
