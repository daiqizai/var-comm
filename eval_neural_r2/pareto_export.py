"""Build the additive Pareto report from completed caches, on CPU only."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from export import audit, metrics, counts, avg, bd, dump
from plan import X, V, T, S, F, M, MF, A3, A2, ds, grants, jobs, Job
from pareto_plan import design, charge, MATCHES
from pareto_b3 import CONV, supplemental, B3, B6
from pareto_analysis import contrast, statistics, theorem
from pareto_report import report


def neural_record(j):
    raw = j.read()
    rows = raw['rows']
    audit(j._replace(arm=A3) if j.arm == MF else j, rows)
    scopes = dict(all=metrics(rows))
    if j.suite == V:
        scopes.update(p_only=metrics(rows[1:]), tail=metrics(rows[4:]))
    entry = dict(job=j._asdict(), metrics=scopes, counts=counts(rows))
    if 'identical_to' in raw:
        src = next(j._replace(arm=a) for a in (A3, M)
                   if j._replace(arm=a).key() == raw['identical_to'])
        assert src.read()['rows'] == rows
        entry.update(identical_to=src.key())
    return entry


def group(batch, runs):
    assert len({j.peak for j in batch}) == 1
    keys = [j.key() for j in batch]
    assert len(keys) == len(set(keys))
    suite = batch[0].suite
    entry = dict(peak=batch[0].peak, runs=keys, frames=len(keys)*ds.SPECS[suite][0])
    for scope in runs[keys[0]]['metrics']:
        entry[scope] = avg([runs[k]['metrics'][scope] for k in keys])
    if suite == X:
        entry['heldout_20'] = avg([runs[j.key()]['metrics']['all'] for j in batch if j.name in ds.EXTRA])
    if 'counts' in runs[keys[0]]:
        tally = Counter()
        for k in keys:
            tally.update(runs[k]['counts'])
        entry['counts'] = dict(tally)
    return entry


def verify_match(label, target, info):
    peak = info['peaks'][label]
    hist = info['history'][label]
    assert [r['peak'] for r in hist] == list(range(target[0].peak, peak+1, 8))
    total = sum(map(charge, target))
    for row in hist:
        batch = [j._replace(arm=MF, peak=row['peak']) for j in target]
        spent = sum(map(charge, batch))
        assert row['total_RE_Frozen'] == total and row['total_RE_A3'] == spent
        assert (spent >= total) == (row['peak'] == peak)
    return batch


def neural():
    source = Path('results_neural_r2.json')
    raw = source.read_bytes()
    result = json.loads(raw)
    result['original_sha256'] = sha256(raw).hexdigest()
    result['matching_prog'] = result.pop('matching')
    runs = result['runs']
    original = jobs(result['matching_prog']['peaks'])
    assert len(runs) == 12294 and {j.key() for j in original} == runs.keys()
    assert all(j.path().is_file() for j in original)
    info = result['matching_frozen'] = json.loads(MATCHES.read_bytes())
    assert len(info['peaks']) == len(info['history']) == 31
    added = Counter()
    for label, target, match in design():
        tab = result['groups'][label]
        batches = [target]
        if match:
            batches.append(verify_match(label, target, info))
        for batch in batches:
            for j in batch:
                if j.key() not in runs:
                    runs[j.key()] = neural_record(j)
                    result['frames'] += ds.SPECS[j.suite][0]
                    added[j.arm] += 1
            tab[batch[0].arm] = group(batch, runs)
        if match:
            gap = tab[MF]['all']['mean_re'] - tab[F]['all']['mean_re']
            assert abs(gap-info['history'][label][-1]['difference']) < 1e-9
    assert len(result['groups']) == 85 and all(F in t for t in result['groups'].values())
    assert sum(ds.SPECS[r['job']['suite']][0] for r in runs.values()) == result['frames']
    result['added_runs'] = dict(added)
    result['protocol'] += [
        'S2_PLH is Prog. S2_PLH_Frozen uses the frozen DCVC-RT weights and BaseMAP calibration. A3_Matched_Frozen uses the A3 monolithic policy.',
        'Frozen matching starts at the nominal grant and increases the peak by 8 RE until total A3 charge reaches the Frozen total, with no quality-based selection. Step size applies to peak, not realized mean charge. Repeated configurations reuse A3 or A3_Matched.',
        'Neural runs and frames include the original export and selected new runs. Trial peaks appear in matching_frozen. Conventional records are separate and keyed by the same Job convention.',
        'All grant curves use Xiph seed 0. B3 uses the R2 nominal point, verified R1 caches and additional CPU x265 runs for the other grants. B6 full-cohort comparisons use seed 0.']
    return result


def conventional(result):
    raw = CONV.read_bytes()
    result['conventional_sha256'] = sha256(raw).hexdigest()
    data = json.loads(raw)
    assert data['complete']
    runs = result['conventional'] = {}
    for r in data['runs'] + list(supplemental()):
        if r['arm'] not in (B3, B6):
            continue
        assert (r['nr_rx'],r['rx_csi'],r['K1_delay'],r['eps_n2a'],r['eps_a2n']) == (4,'pilot_lmmse',1,0,0)
        j = Job(r['split'],r['name'],r['arm'],r['regime'],r['n_re'],r['seed_idx'])
        m = r['metrics']
        assert m['frames'] == ds.SPECS[j.suite][0] and j.key() not in runs
        scopes = dict(all=dict(psnr=m['rgb_psnr_db'], hold_pct=100*m['hold_rate'],
                               p10_psnr=m['p10_psnr_db'], mean_re=m['charged_re_mean'],
                               ms_ssim=m['ms_ssim'], lpips=m['lpips_alex'], max_freeze=m['max_freeze_streak']))
        if j.suite == V:
            scopes['p_only'] = dict(psnr=m['p_psnr_db'], hold_pct=100*m['p_hold_rate'])
        runs[j.key()] = dict(job=j._asdict(), origin=r['origin'], job_id=r['job_id'], metrics=scopes)
    for label, target, _ in design():
        kind = label.split('/')[0]
        if kind not in (*ds.TEST, 'grant'):
            continue
        for arm in ([B3] if kind == 'grant' else [B3, B6]):
            batch = [j._replace(arm=arm) for j in target if arm != B6 or j.seed == 0]
            if batch[0].key() in runs:
                result['groups'][label][arm] = group(batch, runs)


def grant_curves(result):
    for reg in (T, 'AWGN_9dB'):
        for scope in ('all', 'heldout_20'):
            curves = {a: [result['groups'][f'grant/{reg}/{p}'][a][scope] for p in grants]
                      for a in (S, F, A2, A3, B3)}
            table = result['bd'][reg+'/'+scope]
            for left in (F, S):
                for right in (A3, A2, B3):
                    table[contrast(left,right)] = bd(curves[left],curves[right])


def main():
    result = neural()
    conventional(result)
    grant_curves(result)
    stats = statistics(result)
    thm = theorem(result)
    summary = report(result, stats, thm)
    dump('results_pareto_r2.json', result)
    dump('stats_pareto_r2.json', stats)
    dump('theorem1_frozen_vs_prog_r2.json', thm)
    Path('summary_pareto_r2.md').write_text(summary)
    print('Exported', len(result['runs']), 'neural runs and',len(result['conventional']),'conventional runs')


if __name__ == '__main__':
    main()
