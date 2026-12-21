"""Run under env.sh cpu after exporting. Cross-check against the published controls."""
import json
from pathlib import Path
import numpy as np
from plan import X, V, H, F, S, MF, M, A2, A3, ds
from pareto_analysis import CONTRASTS, PRIMARY, ENDPOINTS, contrast
from pareto_b3 import B3, B6


def read(file):
    return json.loads(Path(file+'.json').read_bytes())


def verify():
    old, result = read('results_neural_r2'), read('results_pareto_r2')
    assert all(result['runs'][k] == r for k,r in old['runs'].items())
    assert old['matching'] == result['matching_prog']
    assert result['added_runs'][F] == 1740
    assert len(result['groups']) == 85
    for label,tab in result['groups'].items():
        kind = label.split('/')[0]
        n = (12 if kind == H else 30)*(3 if kind in (V,H) or (kind == X and 'AWGN' not in label) else 1)
        assert len(tab[F]['runs']) == n
        assert MF in tab if kind in (V,H,X,'speed','K1','MIMO') else MF not in tab
        if MF in tab:
            assert len(tab[MF]['runs']) == n
            hist = result['matching_frozen']['history'][label]
            assert hist[-1]['peak'] == tab[MF]['peak']
            assert hist[-1]['difference'] >= 0 and all(r['difference'] < 0 for r in hist[:-1])
            assert np.isclose(tab[MF]['all']['mean_re']-tab[F]['all']['mean_re'],hist[-1]['difference'])
        if kind == 'grant':
            assert len(tab[B3]['runs']) == 30
    for table in result['bd'].values():
        for b in (A3,A2,B3):
            row = table[contrast(F,b)]
            assert np.isfinite([row['bd_psnr_db'],row['bd_cbr_pct']]).all()

    stats = read('stats_pareto_r2')['comparisons']
    for family, old_group in read('stats_r2')['families'].items():
        assert stats[contrast(S,M)][family]['endpoints'] == old_group['endpoints']
    for a,b in CONTRASTS:
        for suite,regs in PRIMARY:
            family = stats[contrast(a,b)][suite+'/all']
            assert family['m'] == len(regs)
            for metric in ENDPOINTS:
                cells = family['endpoints'][metric]
                prev = 0
                for i,q in enumerate(sorted(cells.values(),key=lambda x:x['p'])):
                    prev = max(prev,min(1,(len(regs)-i)*q['p']))
                    assert prev == q['holm_p']
                for reg in regs:
                    tab = result['groups'][suite+'/'+reg]
                    q = cells[reg]
                    assert q['assignments'] == 2**len(ds.names(suite))
                    assert q['exact_count']/q['assignments'] == q['p']
                    assert q['seeds'] == (1 if b == B6 else 3)
                    def mean(arm):
                        runs = result['conventional' if arm in (B3,B6) else 'runs']
                        return np.mean([runs[k]['metrics']['all'][metric] for k in tab[arm]['runs']
                                        if runs[k]['job']['seed'] in family['seeds']])
                    assert np.isclose(mean(a)-mean(b),q['delta'])
                    if b != B6:
                        assert np.isclose(q['mixed']['estimate'],q['delta'])
    thm = read('theorem1_frozen_vs_prog_r2')['comparisons']
    for table in thm.values():
        assert len(table['cells']) == 18
        for scope,checks in table['checks'].items():
            for metric,row in checks.items():
                assert row['n'] == 18
                assert np.isfinite([row['accuracy'],row['pearson'],row['spearman']]).all()
                assert row['correct'] == sum(c[scope]['sign_'+metric] for c in table['cells'].values())
    for scope,checks in read('theorem1_empirical_r2')['checks'].items():
        for metric,row in checks.items():
            for field,value in row.items():
                assert np.isclose(thm[contrast(S,M)]['checks'][scope][metric][field],value)
    print('Pareto coverage, pairing, matching, inference and Prog regression checks passed.')


if __name__ == '__main__':
    verify()
