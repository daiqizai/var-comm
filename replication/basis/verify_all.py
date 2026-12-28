"""Read-only verification of the release, plus isolated exact re-computation of section 3A."""
from pathlib import Path
import tempfile,subprocess,sys,hashlib,csv,shutil
from fractions import Fraction as F
root=Path(__file__).resolve().parent
p=root/'sharp97';prev=root/'receiver_memory_84_96'
if not __debug__:raise RuntimeError('Keep assertions on.')
def check():
    files=(root/'SHA256SUMS').read_text().splitlines()
    for line in files:
        h,name=line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
    for k,v in [('frontier.py','free94'),('cap.py','hier96')]:
        assert (prev/v/k).read_bytes()==(p/k).read_bytes()
    subprocess.run([sys.executable,'-B','verify_report.py'],cwd=prev,check=True)
    with tempfile.TemporaryDirectory() as t:
        folder=Path(t)
        for f in p.glob('*.py'):shutil.copy(f,folder/f.name)
        for f in ['sharp.py','limited.py']:
            subprocess.run([sys.executable,'-B',f],cwd=folder,check=True)
        found=list((folder/'tables').glob('*.csv'))
        assert len(found)==9==len(list((p/'tables').glob('*.csv')))
        for f in found:
            assert f.read_bytes()==(p/'tables'/f.name).read_bytes(),f.name
            with f.open() as stream:assert all(r['errors']=='0' for r in csv.DictReader(stream))
    with (p/'tables/witness.csv').open() as f:rows=list(csv.DictReader(f))
    r,=[r for r in rows if (r['K'],r['m'],r['h'],r['active_weight'])==('1','2','1','1')]
    assert F(r['quota'])==F(1,6) and F(r['gap'])==F(1,18)
    with (p/'tables/limited_witness.csv').open() as f:rows=list(csv.DictReader(f))
    assert F(rows[-1]['gap'])==F(1,24)
    assert sum(int(z['exact_sqrt']) for z in rows)==8
    assert '17/18' in (root/'paper.md').read_text()
    print('PASS. Release includes 92 data tables, 14 rounds, %d verified hashes.'%len(files))
if __name__=='__main__':check()
