"""Verify the development bundle without regenerating any observations."""
from pathlib import Path
import json,csv,hashlib,zipfile
root=Path.cwd()
manifest=json.loads(Path('dev_lock.json').read_text())
events=json.loads(Path('audit_access.json').read_text())
assert all(e['argv'][2]=='dev' and not e['blocked'] for e in events)
assert {n for e in events for n in e['seeds']}==set(range(48))
for key in ('source','results'):
    for name,sha in manifest[key].items():
        assert (root/name).resolve().is_relative_to(root)
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
for name,n in [('live_timing_episodes',3000),('sd15_eval_episodes',108000),('bbh_eval_episodes',94000),
               ('deadline_sweep',72),('forecast_degradation',120),('contrasts',26),('verified_prefixes',2550)]:
    with open(name+'.csv') as f:
        assert sum(1 for _ in csv.reader(f))==n+1
s=json.loads(Path('summary.json').read_text())
assert len(s['gates'])==9 and s['total_gpu_seconds']<600
assert s['sanity']['arith_unequal_depth_masks'][0]==0
assert s['supplemental']['terminal_audit']['max_error']<1e-9
print('Integrity checks passed',s['gates'],s['total_gpu_seconds'])
with zipfile.ZipFile('R4-C3_dev.zip','w',zipfile.ZIP_DEFLATED,compresslevel=5) as pack:
    for d in [root,root/'pre_depth_check',root/'initial_diagnostic']:
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix in ('.py','.cpp','.md','.csv','.json','.log','.sh') and p.name!='codex_run_log.md':
                pack.write(p,p.relative_to(root))
with zipfile.ZipFile('R4-C3_dev.zip') as pack:
    assert pack.testzip() is None
    print(len(pack.namelist()),'verified files')
