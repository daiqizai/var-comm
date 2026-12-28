"""Create the development lock or verify it without opening any holdout."""
from seal import *
import importlib.metadata as md
def require(value,msg):
    if not value:raise RuntimeError(msg)
def checks(lock):
    for path,digest in lock['artifacts'].items():
        require(sha(path)==digest,path)
    for path,digest in lock['permitted_inputs'].items():
        require(path in allowed and sha(path)==digest,path)
    for dep,v in lock['versions'].items():
        require(md.version(dep)==v,dep)
    require(sys.version==lock['python'],'python')
    require(hashlib.sha256(Path('dev_lock.json').read_bytes()).hexdigest()==Path('dev_lock.sha256').read_text().split()[0],'lock')
    print('Verified',len(lock['artifacts']),'artifacts. Eligible:',lock['eligible'])
def freeze():
    summary=json.load(open('summary.json'))
    verification=json.load(open('verification.json'))
    require(verification['status']=='PASS' and verification['maximum_error']<1e-12,'replay')
    require(summary['mode']=='dev' and json.load(open('sanity_check.json'))['status']=='PASS','dev')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','device')
    paths=sorted(p for p in ROOT.iterdir() if p.name not in
        ['dev_lock.json','dev_lock.sha256','codex_run_log.md','freeze_access.json','freeze.log']
        and p.suffix in ('.py','.sh','.pkl','.csv','.gz','.md','.json','.log') and p.is_file())
    for p in paths:
        if p.suffix=='.py':compile(p.read_text(),p.name,'exec')
    versions={k:md.version(k) for k in ['numpy','scipy','scikit-learn','joblib','threadpoolctl']}
    inputs={p:sha(p) for p in sorted(allowed)}
    m=json.load(open(SPEECH))
    require(len(m)==2000 and all(r['speaker'] in SPK for r in m),'FSDD')
    lock=dict(experiment='R4-C1',mode='dev',eligible=summary['eligible'],replay_verified=True,
              gates=summary['gates'],hypotheses=summary['hypotheses'],holdouts='SEALED',
              external_attestation='NOT_VERIFIED',confirmation_execution='NOT_RUN',
              python=sys.version,executable=sys.executable,versions=versions,cpu_only=True,
              protocol=json.load(open('protocol.json')),permitted_inputs=inputs,
              audio_manifest_entries=len(m),models=[p.name for p in paths if p.suffix=='.pkl'],
              artifacts={p.name:sha(p) for p in paths})
    write('dev_lock.json',lock)
    Path('dev_lock.sha256').write_text(sha('dev_lock.json')+'  dev_lock.json\n')
    checks(lock)
if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        # No audit output is changed during a digest-only check.
        sys.addaudithook(hook)
        os.stat=guarded(os.stat);os.lstat=guarded(os.lstat)
        checks(json.load(open('dev_lock.json')))
    elif not sys.argv[1:]:
        install('freeze_access.json');freeze()
    else:raise SystemExit('expected --check or no arguments')
