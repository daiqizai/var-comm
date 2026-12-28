"""Run the archived finite proofs' checks in a fresh output directory and compare every table."""
from pathlib import Path
import subprocess,sys,tempfile,os
def main():
    root=Path(__file__).resolve().parent
    expect=root/'expected'
    with tempfile.TemporaryDirectory(prefix='fallback-') as work:
        for name in ('identities','audit','grid','witnesses','verify_new','verify_finite','verify_integer','verify_low','verify_slope','four_words','verify_profile'):
            print('Running',name,flush=True)
            subprocess.run([sys.executable,'-B',str(root/(name+'.py')),work],check=True,
                           env={**os.environ,'PYTHONOPTIMIZE':'0','PYTHONDONTWRITEBYTECODE':'1'})
        actual=Path(work)
        assert sorted(x.name for x in actual.iterdir())==sorted(x.name for x in expect.iterdir())
        for p in sorted(expect.iterdir()):
            if p.read_bytes()!=(actual/p.name).read_bytes():raise RuntimeError('Reproduction mismatch in '+p.name)
            print('MATCH',p.name)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep Python assertions enabled.')
    main()
