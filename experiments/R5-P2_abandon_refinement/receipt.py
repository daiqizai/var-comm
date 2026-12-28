"""Post-run verification. The append-only access trail and this receipt are excluded from hashing."""
import seal
from seal import read, digest
import csv,json,glob,os,io,re,sys,time,collections
assert sys.argv[1:]==['--mode','dev']
def table(path):
    with open(path) as f: return list(csv.DictReader(f))
def load(path): return json.loads(read(path))
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    summary=load('summary.json')
    assert summary['checks']['unseen_nonmax']==0 and summary['mode']=='dev'
    assert all(digest(read(k))==v for k,v in load('dev_lock.json')['source'].items())
    assert all(x['status']=='0' and float(x['gap'])<=1e-4 for x in table('solver_gaps.csv') if x['method']=='HiGHS')
    challenge=table('posterior_challenge.csv')
    assert len(challenge)==120
    assert all(float(r['gap'])<=float(r['previous_gap'])+1e-9 for r in challenge)
    files=[]
    for pat in ('*.py','*.sh','*.json','*.csv','*.log','REPORT.md','predictability.png'):
        files+=glob.glob(pat)
    hashes={p:digest(read(p)) for p in sorted(files) if p not in ('audit_access.json','receipt.json')}
    replay={}
    if os.path.isfile('.cache/replay.sha256'):
        for r in read('.cache/replay.sha256').decode().splitlines():
            value,p=r.split()
            assert hashes[p]==value
            replay[p]=value
    assert len(replay)==12
    report=read('REPORT.md').decode()
    for link in re.findall(r'\]\(([^)]+)\)',report):
        if '/' not in link and link not in ('audit_access.json','receipt.json'):
            assert link in hashes,link
    for gate,status in summary['gates'].items():
        assert any(gate in line and '**'+status+'**' in line for line in report.splitlines())
    assert len(table('rho_sweep.csv'))==840 and len(table('graded_loss_comparison.csv'))==532
    audit=load('audit_access.json')
    events=[event for rec in audit for event in rec['opens']]
    assert all(event[-1] for event in events)
    external=set(p for p,_,_,_ in events if type(p)==str and '/external_datasets/' in p)
    assert all(p in seal.FILES or p.startswith(seal.TABLES) for p in external) and len(external)==1060
    totals=dict(mode='dev',utc=time.time(),first_audit_finish_utc=audit[0]['utc'],evidence='post-run',
                unique_external_files=len(external),blocked_python_opens=0,audited_opens_before_receipt=len(events),
                confirmation='NOT_RUN',replay_matches=len(replay),matched_outputs=replay,sha256=hashes,
                posterior_followup=dict(comparisons=len(challenge),nodes_limit=30000,
                                    max_primal_improvement=max(float(r['improvement']) for r in challenge),
                                    max_gap_reduction=max(float(r['previous_gap'])-float(r['gap']) for r in challenge),
                                    status=dict(collections.Counter(r['status'] for r in challenge))))
    with open('receipt.json','w') as out: json.dump(totals,out,indent=2)
    print(len(hashes),'artifacts verified',totals['posterior_followup'])
if __name__=='__main__': run()
