"""Verify checksums, independently unpack the four-bit words and recompute all new proof tables."""
import csv,sys,subprocess,math,shutil,tempfile,hashlib,itertools
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as F
base=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Run Python without -O.')
def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def hashes():
    lines=(base/'SHA256SUMS').read_text().splitlines()
    for s in lines:
        h,name=s.split('  ',1)
        assert hashlib.sha256((base/name).read_bytes()).hexdigest()==h,name
    print('Verified',len(lines),'file hashes.',flush=True)
def finite():
    folder=base/'trial/discrete102/tables'
    count=0;configs=0
    for src in ('MHEALTH','PAMAP2','DSADS'):
        def table(n):return read(folder/(src+'_'+n+'.csv'))
        freq={(z['fold'],int(z['x']),int(z['z'])):int(z['test']) for z in table('laws')}
        expected={(x['price'],int(x['cap'])):x for x in table('policies')}
        total=defaultdict(lambda:[0,0,0])
        for filename in ['codebook','price_codebook','deploy_codebook']:
            codes=defaultdict(list)
            for z in table(filename):codes[z['fold'],z['price'],int(z['cap'])].append(z)
            for (fold,p,k),rows in codes.items():
                assert 1<=len(rows)<=16
                mapping={};labels=defaultdict(set);support=set()
                assert {int(e['word']) for e in rows}==set(range(len(rows)))
                for e in rows:
                    x,r,b=map(int,[e['x'],e['record'],e['action']]);mask=int(e['encoder_z_mask'])
                    assert 0<=x<8 and 0<mask<256 and b in (-1,0,1)
                    if r==-1:labels[x].add(b)
                    else:support.add(x)
                    for z in range(8):
                        if not mask&(1<<z):continue
                        assert r in (z,-1) and (x,z) not in mapping
                        mapping[x,z]=(r,b)
                        if filename=='codebook':
                            n=freq[fold,x,z];a=total[p,k]
                            a[0]+=n;a[1]+=n*int(r==z);a[2]+=n*int(b==((x>z)-(x<z)))
                assert len(mapping)==64 and all(len(labels[x])<=k for x in support)
                count+=len(mapping);configs+=1
        assert set(total)==set(expected)
        for key,(n,u,b) in total.items():
            e=expected[key];assert int(e['n'])==n
            assert abs(float(e['accuracy'])-b/n)<1e-9 and abs(float(e['records'])-u/n)<1e-9
            assert float(e['joint_benefit'])==0
        assert all(v['joint']==v['two'] for v in table('frontier'))
        assert max(F(v['exact']) for v in table('frontier'))==F(table('summary')[1]['exact'])
    print('Independently decoded',count,'inputs in',configs,'four-bit tables. Initial held-out service totals match.',flush=True)
def packet():
    p=base/'trial';assert len(list(p.glob('*/tables/*.csv')))==130
    a=[r for f in (p/'assign88/tables').glob('*_audit.csv') for r in read(f)]
    assert len(a)==120 and sum(int(r['n']) for r in a)==4857600 and all(int(r['errors'])==0 for r in a)
    for f in (p/'extra99/tables').glob('*_cache.csv'):
        s=read(f)[0];assert s['any_damaged']==s['flag_zero'] and s['synchronized_errors']=='0'
    for f in (p/'extra99/tables').glob('*_host.csv'):
        again=read(base/'validation'/f.name)
        assert len(again)==3
        for a,b in zip(read(f),again):
            for key in ['source','phase','trials']:assert a[key]==b[key]
    with tempfile.TemporaryDirectory() as t:
        out=Path(t)/'out.csv'
        subprocess.run([sys.executable,'-B',str(base/'tools/snapshot.py'),str(p),str(out)],check=True)
        assert read(out)==read(base/'results.csv')
    print('Packet checks and extracted results verified.',flush=True)
def proofs():
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t)
        for file in (base/'math').glob('*.py'):shutil.copy2(file,tmp/file.name)
        for f in ('extremes.py','pooling.py','independent.py','quota.py'):
            subprocess.run([sys.executable,'-B',str(tmp/f),str(base/'basis')],check=True,cwd=t)
        new=list((tmp/'tables').glob('*.csv'))
        assert len(new)==14==len(list((base/'math/tables').glob('*.csv')))
        for file in new:
            ref=base/'math/tables'/file.name
            if file.read_bytes()==ref.read_bytes():continue
            a=read(file);b=read(ref)
            assert len(a)==len(b)
            for u,v in zip(a,b):
                assert u.keys()==v.keys()
                for key in u:
                    if u[key]!=v[key]:
                        assert '.' in u[key] or 'e-' in u[key]
                        assert math.isclose(float(u[key]),float(v[key]),rel_tol=1e-11,abs_tol=1e-12),(file,key)
    print('Recomputed 14 proof tables.',flush=True)
if __name__=='__main__':
    hashes();finite();packet();proofs()
    if '--legacy' in sys.argv:subprocess.run([sys.executable,'-B',str(base/'basis/verify_all.py')],check=True)
    print('PASS')
