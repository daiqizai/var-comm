"""Cross-check the published matrices against raw jobs and the radio ledger."""
import json
import math
import subprocess
from collections import Counter
from suites import matrix, JOBS, ARMS, phy, ds
from pathlib import Path
import cv2

def main():
    jobs, groups = matrix()
    summary = json.loads(Path('results_conv_r1.json').read_text())
    audit = json.loads(Path('audit_conv_r1.json').read_text())
    assert audit['complete'] and summary['complete']
    assert len(summary['points']) == len(groups) == 232
    assert len(jobs) == 6848
    keys = {x.stem for x in JOBS.glob('*.json')}
    assert keys == jobs.keys()
    counted = Counter()
    refs = {}
    for point in summary['points']:
        assert point['completed'] == point['expected']
        for i, name in enumerate(point['clips']):
            for j, seed_idx in enumerate(point['seeds']):
                k = point['job_ids'][i][j]
                assert jobs[k] == dict(point['condition'], name=name, seed_idx=seed_idx)
                if k not in refs:
                    raw = json.loads((JOBS/(k+'.json')).read_text())
                    refs[k] = raw['metrics']
                    events = raw['log']
                    assert len(events) == ds.SPECS[point['condition']['split']][0]
                    budget = phy.Budget(jobs[k]['n_re'])
                    for r in events:
                        counted[r['outcome']] += 1
                        if r['bytes'] == 0:
                            assert r['outcome'] == 'hold_src_overflow'
                            assert r['charged_re'] == budget.n_pilot
                            continue
                        assert r['crc'] == (r['outcome'] != 'hold_phy_crc')
                        a = jobs[k]
                        flips = phy.feedback(name,a['regime'],r['t'],a['eps_n2a'],a['eps_a2n'],seed_idx) if a['eps_a2n'] else (False,False)
                        if r['mode'] != 'full':
                            assert r['retry'] == (not phy.observe(r['first'],flips[0]))
                        assert r['tx_ack'] == phy.observe(r['outcome'].startswith('ok_'),flips[int(r['retry'])])
                        assert r['charged_re'] == budget.n_pilot + r['data_re']
                        if r['enh_bytes']:
                            assert a['arm'] == ARMS[4] and not r['retry']
                assert refs[k] == {m:arr[i][j] for m,arr in point['per_clip_seed'].items()}
        m = point['mean']
        assert math.isclose(m['holds_per_clip'],sum(m['holds_'+cause] for cause in ('phy_crc','ref_reject','src_overflow')))
        if m['packets']:
            assert math.isclose(sum(m['scale_'+str(n)+'_pct'] for n in (100,75,50,25)),100.)
    assert refs.keys()==jobs.keys() and counted==audit['outcomes']
    assert sum(counted.values())==705384
    for item in audit['figures']:
        path=Path(item['path'])
        assert ds.sha(path.read_bytes())==item['sha256']
        assert cv2.imread(str(path),cv2.IMREAD_UNCHANGED).shape==(720,1280,3)
    assert len(audit['figures'])==len(list(Path('hd_frames_conv').glob('*.png')))==9
    for directory in ('../../arena_r1','../../neural_r1','.'):
        subprocess.run(['sha256sum','--check','--quiet','SHA256SUMS'],cwd=directory,check=True)
    print('Verified all 232 points, 6848 jobs, 705384 frame outcomes, 9 PNG files and 3 manifests.')
if __name__=='__main__':main()
