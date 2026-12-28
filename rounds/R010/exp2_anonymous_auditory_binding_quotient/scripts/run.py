"""Rebuild or replay the locked development study from its only authorized manifest."""
import os
for env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[env] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import json
from pathlib import Path

import audio_features as audio
import evaluate as ev
import models
import selftest
import wire

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'
FROZEN = RESULTS/'frozen_params_sha256.json'
CONFIG = ROOT/'configs/protocol.json'


def subset(pairs, data):
    return {u['utt_id']: data[u['utt_id']] for p in pairs for a in 'ab'
            for u in p['speaker_'+a]['utterances']}


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    RESULTS.mkdir(exist_ok=True)
    splits, jobs, audit = audio.manifest()
    print('Manifest verified', audit, flush=True)
    data = audio.extract(jobs, args.workers)
    assert len(data) == audit['unique_flac']
    print('All FLAC verified and decoded', len(data), flush=True)
    if args.replay:
        model = models.restore(FROZEN)
        assert model['protocol'] == cfg and model['manifest_sha256'] == audit['manifest_sha256']
    else:
        train = splits['dev_train']
        model = models.fit(train, subset(train, data), cfg)
        cal = splits['dev_cal']
        cal_data = subset(cal, data)
        corpus = list(ev.cases(cal, cal_data, wire.prepare_tx(cal_data, model)))
        print('Training complete, calibrating byte allocations', flush=True)
        record = ev.calibrate(corpus, model, cfg, args.workers)
        model.update(record, protocol=cfg, manifest_sha256=audit['manifest_sha256'])
        model = models.freeze(model, FROZEN)
    checks = selftest.check(model)
    print('Pre-evaluation gates passed', checks, flush=True)
    import report
    report.deliver(splits, data, model, dict(**checks, **audit), RESULTS)


if __name__ == '__main__':
    main()
