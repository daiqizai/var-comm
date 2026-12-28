"""Derive the three-source pipeline from the archived validation code."""
from pathlib import Path
import sys, shutil
base=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
for d in 'late58 extra61 follow68 relay69 reserve70 mix71 strong72 select76 review78 align79 chest84 pam85 work86 rows87 assign88 cut90 quota91 proxy95'.split():
    dest=out/d;dest.mkdir(parents=True,exist_ok=True)
    for s in (base/d).iterdir():
        if s.suffix in ['.py','.cpp','.sh']:shutil.copy2(s,dest)
        if s.name=='evidence':shutil.copytree(s,dest/s.name,dirs_exist_ok=True)
    for sub in ('cache','tables','logs'):(dest/sub).mkdir(exist_ok=True)
for d in ('dsads98','extra99'):
    for sub in ('cache','tables','logs','evidence'):(out/d/sub).mkdir(exist_ok=True,parents=True)
def replace(path,x,y):
    s=path.read_text();assert s.count(x)==1
    path.write_text(s.replace(x,y))
replace(out/'chest84/trial.py',"3,18)}","3,18),'DSADS':(BASE/'dsads98',4,19)}")
replace(out/'proxy95/proxy.py',"in [test,('PAMAP2' if test=='MHEALTH' else 'MHEALTH')]:","in ([test] if test=='DSADS' else [test,('PAMAP2' if test=='MHEALTH' else 'MHEALTH')]):")
