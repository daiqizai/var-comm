"""Train and evaluate EXP-1, or replay frozen inference with --eval_only."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch
from threadpoolctl import threadpool_limits

import backbone
import receiver
import statistics_exp1 as stats
from backbone import SEED, S_GRID, SIGMAS, digest


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['manifest', 'svhn_mat', 'ckpt_dir', 'out_dir', 'summary_out']:
        parser.add_argument('--'+name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--eval_only', action='store_true', help='Load frozen weights AND calibration')
    mode.add_argument('--reuse_backbone', action='store_true', help='Fit development calibration only')
    parser.add_argument('--eval_key', help='Single evaluation row-list key for a new --eval_only manifest')
    return parser.parse_args()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def select(manifest, args):
    if args.eval_key or 'dev_explore' not in manifest:
        if not args.eval_only:
            raise ValueError('Training and calibration require the development manifest')
        options = [k for k, v in manifest.items() if isinstance(v, list) and v
                   and isinstance(v[0], dict) and 'mat_index' in v[0] and k != 'backbone_train']
        if args.eval_key:
            assert args.eval_key in options and args.eval_key != 'dev_explore'
            options = [args.eval_key]
        if len(options) != 1:
            raise ValueError('Specify --eval_key for a single evaluation split')
        return [], manifest[options[0]], 'eval'
    dev = manifest['dev_explore']
    assert len(dev) == 7000
    return dev[:3500], dev[3500:], 'dev'


def check_disjoint(rows, state):
    for key, known in [('mat_index', 'train_ids'), ('rgb_sha256', 'train_hashes')]:
        items = [r[key] for r in rows]
        assert len(set(items)) == len(items) and set(items).isdisjoint(state[known])


@torch.inference_mode()
def preflight(nets, images, rows, pairs, out):
    # Four independent pairs with local indexing so no other images are encoded.
    ix = pairs[:4].flatten()
    small = images[ix]
    data, y = receiver.observe(nets, [rows[i] for i in ix], small, np.arange(8).reshape(4, 2), SEED+9)
    # Placeholder identity maps test serialization, never used as fitted weights.
    identity = [1., 0., 0.]
    receiver.predict(data, dict(temp=identity, global2=identity, by_sigma=[identity]*3))
    _, err = stats.verify_log(out/'preflight.jsonl', data, y)
    # At vanishing noise the channel-only and posterior decisions agree for
    # observations equal to either clean endpoint. Adaptive DDIM tends to identity.
    z = nets[1](small)
    llr = (z[::2]-z[1::2]).square().sum(1) / (2*1.e-8)
    assert (llr > max(S_GRID)).all()
    ctx = torch.zeros(8, 10, device='cuda')
    digit = torch.tensor([rows[i]['digit'] for i in ix], device='cuda')
    ctx.scatter_(1, digit[:, None], .5)
    ctx.scatter_(1, digit.view(-1, 2).flip(1).reshape(-1, 1), .5)
    zhat = receiver.denoise(nets[3], z, ctx, z.new_full((8, 1), 1.e-4))
    drift = (zhat-z).abs().max().item()
    assert drift < .01
    return dict(pairs=4, rows=len(y), max_log_error=err, high_snr_max_latent_drift=drift,
                min_clean_abs_llr=llr.min().item(), max_llr_error=llr_error(data),
                receiver_inputs=['Y', 'ordered binary context digits', 'S', 'policy-visible sigma'])


def llr_error(data):
    return float(np.abs(data['Lambda']-data['S']-data['L_star']).max())


def main(args):
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    backbone.configure()
    out, ckpt = args.out_dir, args.ckpt_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    cal, rows, tag = select(manifest, args)
    calpath = ckpt/'calibration.json'
    if not args.eval_only and calpath.exists():
        raise FileExistsError('Use --eval_only with existing calibration')
    if not args.eval_only and not args.reuse_backbone:
        backbone.train(args.manifest, args.svhn_mat, ckpt)
    nets, state = backbone.restore(ckpt)
    check_disjoint(cal + rows, state)
    if cal:
        assert state['train_hashes'] == [v['rgb_sha256'] for v in manifest['backbone_train']]
    model_hash = digest(ckpt/'backbone.pt')
    if args.eval_only:
        calibration = json.loads(calpath.read_text())
        assert calibration['model_sha256'] == model_hash
        assert calibration['receiver_sha256'] == digest(receiver.__file__)
        check_disjoint(rows, calibration)
        if tag == 'dev':
            assert calibration['manifest_sha256'] == digest(args.manifest)
    images, labels = backbone.load_rows(args.svhn_mat, rows)
    pairs = receiver.make_pairs(rows, SEED+2)
    assert tag != 'dev' or len(pairs) == 765
    checks = preflight(nets, images, rows, pairs, out)
    print('preflight', checks, flush=True)
    clean = torch.cat([nets[0](v) for v in images.split(512)]).argmax(1)
    accuracy = float((clean == labels).double().mean())
    print('clean reader accuracy', accuracy, flush=True)
    if accuracy < .91 and not args.eval_only:
        raise RuntimeError('Reader below the required clean accuracy')
    if not args.eval_only:
        cal_images, _ = backbone.load_rows(args.svhn_mat, cal)
        cpairs = receiver.make_pairs(cal, SEED+1)
        assert len(cpairs) == 765
        examples, cy = receiver.observe(nets, cal, cal_images, cpairs, SEED+3)
        weights = receiver.fit_calibration(examples)
        receiver.predict(examples, weights)
        stats.write_log(out/'dev_cal_per_sample.jsonl', examples, cy)
        calibration = dict(weights=weights, model_sha256=model_hash, pairs=len(cpairs),
                           manifest_sha256=digest(args.manifest), receiver_sha256=digest(receiver.__file__),
                           train_hashes=[r['rgb_sha256'] for r in cal], train_ids=[r['mat_index'] for r in cal],
                           max_llr_error=llr_error(examples))
        save(calpath, calibration)
        print('calibration frozen', weights, flush=True)
    data, y = receiver.observe(nets, rows, images, pairs, SEED+4 if tag == 'dev' else SEED+5)
    receiver.predict(data, calibration['weights'])
    logfile = out/(tag+'_per_sample.jsonl')
    replay, log_error = stats.verify_log(logfile, data, y)
    print('verified log, running paired bootstrap', flush=True)
    results = stats.summarize(replay)
    assert digest(ckpt/'backbone.pt') == model_hash
    summary = dict(experiment='EXP-1', split='dev_eval' if tag == 'dev' else 'eval',
                   manifest_sha256=digest(args.manifest), model_sha256=model_hash,
                   calibration_sha256=digest(calpath), log_sha256=digest(logfile),
                   source_sha256={Path(p).name: digest(p) for p in
                                  (__file__, backbone.__file__, receiver.__file__, stats.__file__)},
                   seed=SEED, backbone_train=len(state['train_ids']), eval_sources=len(rows),
                   paired_sources=len(pairs)*2, eval_pairs=len(pairs), rows=len(y),
                   cal_pairs=calibration['pairs'], calibration=calibration['weights'],
                   reader_clean_accuracy=accuracy, reader_correct=int((clean == labels).sum()),
                   preflight=checks, max_log_error=log_error, max_llr_error=llr_error(data),
                   cal_max_llr_error=calibration['max_llr_error'],
                   normalized_perp_power=float(data['perp_power'].mean()),
                   grid=dict(S=S_GRID, L_star=receiver.LEVELS, sigma=SIGMAS, swaps=2),
                   posterior_audit=[dict(L_star=l, expected=float(expit(l)),
                                         observed=float((data['X'][data['L_star']==l] == 1).mean()))
                                    for l in receiver.LEVELS],
                   bootstrap=dict(unit='image pair', resamples=stats.REPLICATES, seed=SEED+100,
                                  method='paired percentile 95%, fixed calibration'),
                   results=results)
    save(args.summary_out, summary)
    print('saved', args.summary_out.name, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api='blas'):
        main(arguments())
