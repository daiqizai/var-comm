import guard
from analysis_b import *
import hashlib

def verify():
    # The numerical report must survive re-aggregation from CSV alone.
    files=['stage_a_summary.json','stage_b_summary.json','gate_verdict.json','stage_b_per_trajectory.csv']
    old=[(R/path).read_bytes() for path in files]
    original=Path("REPORT.md").read_bytes()
    stage_a()
    stage_b()
    from report import report
    report()
    assert original==Path("REPORT.md").read_bytes()
    assert old==[(R/path).read_bytes() for path in files]
    for name in ['stage_b_episodes','stage_b_fixed_source_intervention']:
        x=read(name)
        m=x[x.unit=='m'].set_index(['episode','budget','method','b']).sort_index()
        cm=x[x.unit=='cm'].set_index(['episode','budget','method','b']).sort_index()
        assert m.index.equals(cm.index)
        np.testing.assert_allclose(m.cm,cm.cm,atol=1e-9,rtol=0)
        assert (m.code==cm.code).all() and (m.points==cm.points).all()
        print(name,'max translation difference (cm)',(m.cm-cm.cm).abs().max())
        print('Different messages after change of units:',(m.code!=cm.code).sum())
        assert (m.initial_cm.between(3,6)).all()
    a=read('stage_a_instances')
    assert (a.groupby(['unit','regime','budget','method','b']).size()==2000).all()
    assert (a.rev==np.where(a.b==0,0,a.b+2)).all()
    assert (a.points==(a.fwd-6)//32).all()
    assert (a.risk_cm2>0).all()
    assert (a.code>=-1).all() and (a.code<2**a.b).all()
    for u,x in a.groupby('unit'):
        for b in RATES:
            for real,fake in [(V,SV),(U,SH)]:
                sel=x[(x.b==b)&(x.budget==256)]
                np.testing.assert_array_equal(*[np.sort(sel[sel.method==m].code) for m in (real,fake)])
    counts={p.name:len(read(p.stem)) for p in sorted(R.glob('*.csv'))}
    print('All CSVs finite',counts)
    for f in sorted(R.glob('*.json')):
        def bad(x):
            raise ValueError(x)
        json.loads(f.read_text(),parse_constant=bad)
    guard.record('verify')
    assert json.loads((R/'holdout_guard_log.json').read_text())['violations']==0
    paths=[Path('REPORT.md'),Path('report_template.md'),*sorted(Path('.').glob('*.py')),Path('risk.c'),*sorted(R.glob('*.csv')),*sorted(R.glob('*.json'))]
    (R/'sha256.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n' for p in paths))
    print('CSV reconstruction is byte-identical.')

if __name__=='__main__':
    verify()
