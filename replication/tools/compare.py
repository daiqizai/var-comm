"""Compare two independent computations, retaining machine-dependent timings separately."""
import sys,csv
from pathlib import Path
left,right=map(Path,sys.argv[1:3])
def files(d):return {s.relative_to(d) for s in d.glob('*/tables/*.csv')}
p=files(left);q=files(right)
assert p==q and len(p)==130,(len(p),len(q),p^q)
fixed=timed=0
for k in sorted(p):
    if k.name.endswith('_host.csv'):
        a,b=[list(csv.DictReader((s/k).open())) for s in (left,right)]
        assert len(a)==len(b)==3
        for x,y in zip(a,b):
            assert all(x[t]==y[t] for t in ('source','phase','trials'))
            for z in [x,y]:
                assert 0<float(z['median_us'])<=float(z['p95_us'])<=float(z['p99_us'])
        timed+=1
    else:
        assert (left/k).read_bytes()==(right/k).read_bytes(),str(k)
        fixed+=1
print(f'{fixed} deterministic CSV tables match byte for byte. {timed} timing tables agree on workload.')
